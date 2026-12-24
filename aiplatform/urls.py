from __future__ import annotations

from django.contrib import admin
from django.urls import include, path

from apps.dashboard.views import sign_in

urlpatterns = [
    path("", include("apps.dashboard.urls")),
    path("accounts/login/", sign_in),
    path("accounts/", include("django.contrib.auth.urls")),
    path("api/", include("apps.api.urls")),
    path("admin/", admin.site.urls),
]
