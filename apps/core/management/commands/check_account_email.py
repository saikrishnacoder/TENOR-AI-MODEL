"""Check the configured account-mail connection without sending a message."""

from smtplib import SMTPAuthenticationError

from django.conf import settings
from django.core.mail import get_connection
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Check SMTP authentication for signup and password recovery without sending mail."

    def handle(self, *args, **options):
        if not settings.EMAIL_RECOVERY_ENABLED:
            raise CommandError("Account email is unavailable. Check the SMTP sender, credentials and TLS settings.")

        try:
            connection = get_connection(fail_silently=False)
            try:
                opened = connection.open()
            finally:
                connection.close()
        except SMTPAuthenticationError as exc:
            advice = "Check the SMTP username and credential."
            if settings.EMAIL_HOST.casefold().rstrip(".") == "smtp.gmail.com":
                advice = "Check that EMAIL_HOST_USER is the Gmail account that issued the App Password."
            raise CommandError(f"SMTP {exc.smtp_code}: authentication rejected. {advice}") from None
        except (OSError, ValueError):
            raise CommandError("Could not open the configured SMTP connection. Check the host, port and TLS.") from None

        if not opened:
            raise CommandError("The configured mail backend did not open an SMTP connection.")
        self.stdout.write(self.style.SUCCESS("SMTP authentication succeeded."))
