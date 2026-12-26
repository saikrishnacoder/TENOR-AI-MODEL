-- Apply as postgres in a single transaction in the TENOR AI database.
CREATE OR REPLACE FUNCTION tenor_ai.restrict_public_signup()
RETURNS trigger LANGUAGE plpgsql SECURITY INVOKER SET search_path = '' AS $$
BEGIN
    IF NEW.is_superuser OR NEW.is_staff THEN
        RAISE EXCEPTION 'Public signup can only create standard accounts';
    END IF;
    NEW.is_active := false;
    RETURN NEW;
END;
$$;

REVOKE ALL ON FUNCTION tenor_ai.restrict_public_signup() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION tenor_ai.restrict_public_signup() TO tenor_ai_migrator;

-- The migration role owns the Django table. Restore the original role
-- membership before committing the transaction.
GRANT tenor_ai_migrator TO postgres WITH SET TRUE GRANTED BY postgres;
SET LOCAL ROLE tenor_ai_migrator;

CREATE OR REPLACE TRIGGER restrict_public_signup
BEFORE INSERT ON tenor_ai.auth_user
FOR EACH ROW WHEN (current_user = 'tenor_ai_runtime')
EXECUTE FUNCTION tenor_ai.restrict_public_signup();

GRANT INSERT (username, password, email, first_name, last_name, date_joined,
              last_login, is_active, is_staff, is_superuser),
      UPDATE (is_active)
ON tenor_ai.auth_user TO tenor_ai_runtime;

RESET ROLE;
REVOKE tenor_ai_migrator FROM postgres GRANTED BY postgres;
