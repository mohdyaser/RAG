"""
DRF serializers for the API.
"""
from rest_framework import serializers
from .models import Document, Chunk, ChatSession, ChatMessage


class DocumentSerializer(serializers.ModelSerializer):
    chunk_count = serializers.IntegerField(source="chunks.count", read_only=True)

    class Meta:
        model = Document
        fields = [
            "id", "filename", "file_path", "total_pages",
            "language", "file_size_bytes", "chunk_count", "created_at",
        ]


class ChunkSerializer(serializers.ModelSerializer):
    document_filename = serializers.CharField(
        source="document.filename", read_only=True
    )

    class Meta:
        model = Chunk
        fields = [
            "id", "document_id", "document_filename", "content",
            "chunk_index", "page_number", "metadata", "created_at",
        ]


class ChatMessageSerializer(serializers.ModelSerializer):
    class Meta:
        model = ChatMessage
        fields = ["id", "session_id", "role", "content", "citations", "created_at"]
        read_only_fields = ["id", "created_at"]


class ChatSessionSerializer(serializers.ModelSerializer):
    messages = ChatMessageSerializer(many=True, read_only=True)
    message_count = serializers.IntegerField(source="messages.count", read_only=True)

    class Meta:
        model = ChatSession
        fields = ["id", "title", "message_count", "messages", "created_at", "updated_at"]
        read_only_fields = ["id", "created_at", "updated_at"]


class ChatSessionListSerializer(serializers.ModelSerializer):
    """Lighter serializer for listing sessions (no messages)."""
    message_count = serializers.IntegerField(source="messages.count", read_only=True)

    class Meta:
        model = ChatSession
        fields = ["id", "title", "message_count", "created_at", "updated_at"]


class ChatRequestSerializer(serializers.Serializer):
    """Input for the chat endpoint."""
    message = serializers.CharField(help_text="User's message to the chatbot.")
    session_id = serializers.UUIDField(
        required=False,
        help_text="Existing session ID. If omitted, a new session is created.",
    )


class CitationSerializer(serializers.Serializer):
    """A single citation in a chat response."""
    source = serializers.CharField()
    page = serializers.IntegerField(allow_null=True)
    chunk_text = serializers.CharField()


class ChatResponseSerializer(serializers.Serializer):
    """Output from the chat endpoint."""
    session_id = serializers.UUIDField()
    message = serializers.CharField()
    citations = CitationSerializer(many=True)
