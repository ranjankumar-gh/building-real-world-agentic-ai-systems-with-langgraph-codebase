-- Chapter 23: lines about who did what may be added, and never changed or deleted.
-- Run it once, as the owner of the table, and let Atlas connect as another user, one
-- that can't drop a trigger. The owner still can, and so can whoever runs the server.
CREATE OR REPLACE FUNCTION daybook_only_grows() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.prefix = 'audit' OR OLD.prefix LIKE 'audit.%' THEN
        RAISE EXCEPTION 'the daybook only grows';
    END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS daybook ON store;
CREATE TRIGGER daybook BEFORE UPDATE OR DELETE ON store
    FOR EACH ROW EXECUTE FUNCTION daybook_only_grows();
