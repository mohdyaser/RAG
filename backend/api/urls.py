"""
API URL configuration.
"""
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views

router = DefaultRouter()
router.register(r"documents", views.DocumentViewSet, basename="document")
router.register(r"chat/sessions", views.ChatSessionViewSet, basename="chatsession")

urlpatterns = [
    path("chat/", views.chat, name="chat"),
    path("health/", views.health, name="health"),
    path("", include(router.urls)),
]
