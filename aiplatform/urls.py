from __future__ import annotations

from django.contrib import admin
from django.contrib.auth.views import PasswordChangeView, PasswordResetConfirmView
from django.urls import include, path

from apps.dashboard.auth_views import (
    AccountPasswordChangeForm, AccountSetPasswordForm, ConfiguredPasswordResetView,
    account_create, account_verify, verification_resend,
)

urlpatterns = [
    path("accounts/create/", account_create, name="account_create"),
    path("accounts/verify/<str:token>/", account_verify, name="account_verify"),
    path("accounts/verify/", verification_resend, name="verification_resend"),
    path("accounts/password_reset/", ConfiguredPasswordResetView.as_view(), name="password_reset"),
    path("accounts/reset/<uidb64>/<token>/", PasswordResetConfirmView.as_view(
        form_class=AccountSetPasswordForm,
    ), name="password_reset_confirm"),
    path("accounts/password_change/", PasswordChangeView.as_view(
        form_class=AccountPasswordChangeForm,
    ), name="password_change"),
    path("", include("apps.dashboard.urls")),
    path("accounts/", include("django.contrib.auth.urls")),
    path("api/", include("apps.api.urls")),
    path("admin/", admin.site.urls),
]
