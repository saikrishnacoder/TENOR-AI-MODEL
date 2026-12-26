"""Session-scoped direct chat with the configured inference backend."""
from __future__ import annotations

from django import forms
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import DatabaseError
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods, require_POST

from apps.core.chat_limits import reserve_chat
from apps.core.inference import backend_for, inference_readiness
from apps.core.model_policy import inference_unavailable
from inference.base import ChatMessage, InferenceError, InferenceRateLimited

SESSION_KEY = "direct_chat_turns"
MAX_TURNS = 6
CONTEXT_CHARS = 2600


class ChatForm(forms.Form):
    prompt = forms.CharField(
        label="Message", max_length=1200, widget=forms.Textarea(attrs={"rows": 3}),
    )


def conversation(turns, prompt):
    remaining = CONTEXT_CHARS - len(prompt)
    selected = []
    for question, answer in reversed(turns):
        remaining -= len(question) + len(answer)
        if remaining < 0:
            break
        selected.append((question, answer))
    messages = [ChatMessage("system", "Answer the user's question directly and concisely in plain text.")]
    for question, answer in reversed(selected):
        messages.extend((ChatMessage("user", question), ChatMessage("assistant", answer)))
    messages.append(ChatMessage("user", prompt))
    return messages


def generate_reply(account_id, turns, prompt):
    try:
        retry_after = reserve_chat(account_id)
    except DatabaseError:
        return None, 503, "Chat is temporarily unavailable. Please try again.", None
    if retry_after is not None:
        return None, 429, f"Your account has reached its chat limit. Try again in {retry_after} seconds.", retry_after

    try:
        reply = backend_for().generate(conversation(turns, prompt), max_tokens=256)
        if not reply.text.strip():
            raise InferenceError("The model returned an empty response")
    except InferenceRateLimited as exc:
        return None, 429, "Chat is busy. Wait a moment and try again.", exc.retry_after
    except InferenceError:
        return None, 503, "The model service is unavailable. Try again when Mini is online.", None
    return reply.text.strip()[:4000], 200, "", None


@never_cache
@login_required
@require_http_methods(["GET", "POST"])
def chat(request):
    turns = request.session.get(SESSION_KEY, [])
    form = ChatForm(request.POST if request.method == "POST" else None)
    unavailable = inference_unavailable()
    status = 200
    error = ""
    retry_after = None
    if request.method == "POST":
        if unavailable:
            status = 503
        elif not form.is_valid():
            status = 400
        else:
            prompt = form.cleaned_data["prompt"]
            reply, status, error, retry_after = generate_reply(request.user.pk, turns, prompt)
            if reply is not None:
                request.session[SESSION_KEY] = (turns + [[prompt, reply]])[-MAX_TURNS:]
                return redirect("dashboard:chat")
    response = render(request, "dashboard/chat.html", {
        "form": form,
        "turns": turns,
        "unavailable": unavailable,
        "local_only": settings.AI_LOCAL_ONLY,
        "error": error,
        "mini_offline": request.method == "GET" and not unavailable and inference_readiness() == "unavailable",
        "nav": "chat",
    }, status=status)
    if retry_after is not None:
        response["Retry-After"] = str(retry_after)
    return response


@login_required
@require_POST
def clear_chat(request):
    request.session.pop(SESSION_KEY, None)
    return redirect("dashboard:chat")
