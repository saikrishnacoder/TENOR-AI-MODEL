from django.contrib.auth.models import User
from django.test import TestCase
from rest_framework.test import APIClient

from apps.agents.models import Run
from apps.knowledge.models import Document
from apps.memory.models import MemoryItem
from apps.training.models import Dataset


class AccountDataBoundariesTests(TestCase):
    def setUp(self):
        self.alice = User.objects.create_user(username="alice", password="alice-password-184!")
        self.bob = User.objects.create_user(username="bob", password="bob-password-294!")
        self.alice_run = Run.objects.create(
            objective="Alice private task", backend="scripted", model="scripted", created_by=self.alice,
        )
        self.bob_run = Run.objects.create(
            objective="Bob private task", backend="scripted", model="scripted", created_by=self.bob,
        )
        self.alice_document = Document.objects.create(
            title="Alice notes", content="Private knowledge owned by Alice.", created_by=self.alice,
        )
        self.bob_document = Document.objects.create(
            title="Bob notes", content="Private knowledge owned by Bob.", created_by=self.bob,
        )
        self.alice_memory = MemoryItem.objects.create(
            scope=MemoryItem.Scope.LONG, kind=MemoryItem.Kind.FACT, content="Alice memory", user=self.alice,
        )
        self.bob_memory = MemoryItem.objects.create(
            scope=MemoryItem.Scope.LONG, kind=MemoryItem.Kind.FACT, content="Bob memory", user=self.bob,
        )
        self.alice_dataset = Dataset.objects.create(name="Alice set", created_by=self.alice)
        self.bob_dataset = Dataset.objects.create(name="Bob set", created_by=self.bob)
        self.api = APIClient()
        self.api.force_authenticate(self.alice)

    def test_api_records_are_scoped_to_the_authenticated_account(self):
        for path in (
            f"/api/runs/{self.bob_run.pk}/",
            f"/api/knowledge/{self.bob_document.pk}/",
            f"/api/memory/{self.bob_memory.pk}/",
            f"/api/datasets/{self.bob_dataset.pk}/",
        ):
            self.assertEqual(self.api.get(path).status_code, 404, path)

        self.assertEqual(self.api.get(f"/api/runs/{self.alice_run.pk}/").status_code, 200)
        self.assertEqual(self.api.get(f"/api/knowledge/{self.alice_document.pk}/").status_code, 200)
        self.assertEqual(self.api.get(f"/api/memory/{self.alice_memory.pk}/").status_code, 200)
        self.assertEqual(self.api.get(f"/api/datasets/{self.alice_dataset.pk}/").status_code, 200)

    def test_evaluation_runs_are_restricted_to_staff(self):
        self.assertEqual(self.api.get("/api/eval-runs/").status_code, 403)

    def test_non_staff_cannot_change_the_shared_model_catalog(self):
        response = self.api.post("/api/models/", {
            "name": "Injected model", "slug": "injected-model", "backend": "openai_compatible",
        }, format="json")

        self.assertEqual(response.status_code, 403)
