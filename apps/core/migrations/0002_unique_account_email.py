from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("auth", "0012_alter_user_first_name_max_length"),
        ("core", "0001_initial"),
    ]

    operations = [
        migrations.RunSQL(
            sql=(
                "CREATE UNIQUE INDEX tenor_auth_user_email_identity_uniq "
                "ON auth_user (LOWER(TRIM(email))) WHERE TRIM(email) <> ''"
            ),
            reverse_sql="DROP INDEX tenor_auth_user_email_identity_uniq",
        ),
    ]
