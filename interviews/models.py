from django.db import models
from django.contrib.auth.models import User

class InterviewQA(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="interview_qas")
    question = models.TextField()
    constraints = models.TextField(blank=True, null=True)
    answer = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"QA({self.user.username}) {self.created_at:%Y-%m-%d}"
