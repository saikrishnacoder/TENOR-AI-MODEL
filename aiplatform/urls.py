from __future__ import annotations

from django.contrib import admin
from django.urls import include, path

from apps.dashboard.auth_views import account_create

urlpatterns = [
    path("accounts/create/", account_create, name="account_create"),
    path("", include("apps.dashboard.urls")),
    path("accounts/", include("django.contrib.auth.urls")),
    path("api/", include("apps.api.urls")),
    path("admin/", admin.site.urls),
]
