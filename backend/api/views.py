"""
API views for the Agentic RAG system.
"""
from rest_framework import viewsets, status
from rest_framework.decorators import api_view
from rest_framework.response import Response
from drf_spectacular.utils import extend_schema

from .models import Document, ChatSession, ChatMessage
from .serializers import (
    DocumentSerializer,
    ChatSessionSerializer,
    ChatSessionListSerializer,
    ChatMessageSerializer,
    ChatRequestSerializer,
    ChatResponseSerializer,
)


class DocumentViewSet(viewsets.ReadOnlyModelViewSet):
    """List and retrieve indexed documents."""
    queryset = Document.objects.all()
    serializer_class = DocumentSerializer


class ChatSessionViewSet(viewsets.ModelViewSet):
    """Manage chat sessions."""
    queryset = ChatSession.objects.all()

    def get_serializer_class(self):
        if self.action == "list":
            return ChatSessionListSerializer
        return ChatSessionSerializer


@extend_schema(
    request=ChatRequestSerializer,
    responses={200: ChatResponseSerializer},
    description="Send a message and receive a RAG-augmented response.",
    tags=["Chat"],
)
@api_view(["POST"])
def chat(request):
    """
    Main chat endpoint.
    Accepts a user message, runs the agentic RAG pipeline,
    and returns the response with citations.
    """
    serializer = ChatRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)

    user_message = serializer.validated_data["message"]
    session_id = serializer.validated_data.get("session_id")

    # Get or create session
    if session_id:
        try:
            session = ChatSession.objects.get(id=session_id)
        except ChatSession.DoesNotExist:
            return Response(
                {"error": "Session not found"},
                status=status.HTTP_404_NOT_FOUND,
            )
    else:
        session = ChatSession.objects.create(title=user_message[:50])

    # Save user message
    ChatMessage.objects.create(
        session=session,
        role="user",
        content=user_message,
    )

    # Load conversation history for multi-turn context
    history_msgs = ChatMessage.objects.filter(session=session).order_by("created_at")
    conversation_history = [
        {"role": msg.role, "content": msg.content}
        for msg in history_msgs
    ]

    # Run the agentic RAG pipeline via LangGraph
    try:
        from agents.graph import run_agent
        result = run_agent(
            query=user_message,
            conversation_history=conversation_history,
        )
        assistant_reply = result["answer"]
        citations = result["citations"]
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"Agent pipeline error: {e}")
        assistant_reply = f"Sorry, an error occurred while processing your question: {str(e)}"
        citations = []

    # Save assistant message
    ChatMessage.objects.create(
        session=session,
        role="assistant",
        content=assistant_reply,
        citations=citations,
    )

    # Update session title if it was auto-created
    session.save()  # triggers updated_at

    return Response(
        ChatResponseSerializer({
            "session_id": session.id,
            "message": assistant_reply,
            "citations": citations,
        }).data,
        status=status.HTTP_200_OK,
    )


@extend_schema(
    responses={200: {"type": "object", "properties": {"status": {"type": "string"}}}},
    description="Health check endpoint.",
    tags=["System"],
)
@api_view(["GET"])
def health(request):
    """Health check."""
    return Response({"status": "ok"})
