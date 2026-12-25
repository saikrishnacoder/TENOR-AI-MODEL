from __future__ import annotations

import hmac

from django import forms
from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from django.core.exceptions import ValidationError
from django.shortcuts import redirect, render
from django.utils.cache import add_never_cache_headers
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_http_methods


class InviteSignupForm(UserCreationForm):
    invite_code = forms.CharField(
        label="Invitation code",
        strip=False,
        widget=forms.PasswordInput(attrs={"autocomplete": "one-time-code"}),
    )

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username",)

    def clean_invite_code(self):
        supplied = self.cleaned_data["invite_code"]
        expected = settings.ACCOUNT_SIGNUP_INVITE_CODE
        if not expected or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            raise ValidationError("That invitation code is invalid.")
        return supplied


@require_http_methods(["GET", "POST"])
def account_create(request):
    if request.user.is_authenticated:
        return redirect("dashboard:overview")

    if not settings.ACCOUNT_SIGNUP_INVITE_CODE:
        response = render(request, "registration/signup.html", {"signup_closed": True})
        add_never_cache_headers(response)
        return response

    form = InviteSignupForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        target = request.POST.get("next") or request.GET.get("next") or "/"
        if not url_has_allowed_host_and_scheme(
            target,
            allowed_hosts={request.get_host()},
            require_https=request.is_secure(),
        ):
            target = "/"
        return redirect(target)

    response = render(request, "registration/signup.html", {"form": form})
    add_never_cache_headers(response)
    return response
