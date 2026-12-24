from importlib import import_module
from types import SimpleNamespace

from django.apps import apps
from django.contrib.auth.models import User
from django.db import connection
from django.test import TestCase

from apps.api.serializers import ModelSerializer

from .catalogue import CATALOGUE
from .models import License, ModelArtifact


class ModelLicenseTests(TestCase):
    def test_registry_links_terms_and_flags_conditional_models(self):
        for entry in CATALOGUE:
            model = ModelArtifact.objects.create(**entry)
            self.assertIn(model.license, License.values)
            self.assertTrue(model.license_url.startswith("https://"))
            if model.family in {"Llama", "Gemma"}:
                self.assertFalse(model.commercial_use)
                self.assertTrue(model.requires_license_review)
                self.assertIs(ModelSerializer(model).data["requires_license_review"], True)
        self.client.force_login(User.objects.create_user("reviewer"))
        response = self.client.get("/models/")
        self.assertContains(response, "Review required", count=2)
        self.assertContains(response, "Llama 3.2 Community Licence")
        self.assertContains(response, "Hosted services must pass on use restrictions")
        self.assertContains(response, "underlying Qwen model")
        self.assertNotContains(response, "Llama 3.1 Community Licence")
        for entry in CATALOGUE:
            self.assertContains(response, f'href="{entry["license_url"]}"')

    def test_unknown_or_custom_terms_are_never_marked_standard(self):
        for license_id in (License.UNKNOWN, License.LLAMA_COMMUNITY, License.GEMMA_TERMS, "custom"):
            model = ModelArtifact(license=license_id, commercial_use=True)
            self.assertTrue(model.requires_license_review)

    def test_migration_corrects_only_original_models_and_preserves_operator_notes(self):
        entries = {entry["family"]: entry for entry in CATALOGUE}
        llama = ModelArtifact.objects.create(**{
            **entries["Llama"],
            "license": License.LLAMA_COMMUNITY,
            "commercial_use": True,
            "notes": "Operator notes",
        })
        gemma = ModelArtifact.objects.create(**{
            **entries["Gemma"],
            "commercial_use": True,
            "notes": "Gemma Terms of Use: commercial use permitted, with use restrictions that must be passed on.",
        })
        custom = ModelArtifact.objects.create(
            name="Operator model", slug="operator-model", hf_repo=llama.hf_repo,
            license=License.LLAMA_COMMUNITY, license_url=llama.license_url, commercial_use=True,
        )
        migration = import_module("apps.registry.migrations.0002_correct_model_licenses")
        migration.correct_builtin_licenses(apps, SimpleNamespace(connection=connection))
        for model in (llama, gemma, custom):
            model.refresh_from_db()
        self.assertEqual(llama.license, License.LLAMA_32_COMMUNITY)
        self.assertEqual(llama.notes, "Operator notes")
        self.assertFalse(llama.commercial_use)
        self.assertEqual(gemma.notes, entries["Gemma"]["notes"])
        self.assertFalse(gemma.commercial_use)
        self.assertEqual(custom.license, License.LLAMA_COMMUNITY)
        self.assertTrue(custom.commercial_use)
