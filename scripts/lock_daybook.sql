-- Chapter 23: lines about who did what may be added, and never changed or deleted.
-- Run it as the owner of the tables, after scripts/setup_checkpointer.py and
-- scripts/setup_store.py, and again when you've added a table.
--
-- Atlas has to connect as another user, one that owns nothing. Make it first, once:
--     CREATE ROLE atlas_app LOGIN PASSWORD '...';
-- Below it gets exactly what Atlas needs. "GRANT ALL" would be too much, because it
-- includes TRUNCATE and TRIGGER. Without that user, the script stops and changes nothing.
--
-- What's left: this user can still add a false line. And the owner of the tables, or
-- whoever runs the server, can take the lock off again.
BEGIN;
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'atlas_app') THEN
        RAISE EXCEPTION 'nothing is locked yet: create the user atlas_app first';
    END IF;
END $$;
CREATE OR REPLACE FUNCTION daybook_only_grows() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'TRUNCATE'  -- it would empty the daybook along with everything else
        OR OLD.prefix = 'audit' OR OLD.prefix LIKE 'audit.%'
    THEN
        RAISE EXCEPTION 'the daybook only grows';
    END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    IF NEW.prefix = 'audit' OR NEW.prefix LIKE 'audit.%' THEN  -- moved in from elsewhere
        RAISE EXCEPTION 'the daybook only grows';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS daybook ON store;
CREATE TRIGGER daybook BEFORE UPDATE OR DELETE ON store
    FOR EACH ROW EXECUTE FUNCTION daybook_only_grows();
DROP TRIGGER IF EXISTS daybook_whole ON store;
CREATE TRIGGER daybook_whole BEFORE TRUNCATE ON store
    FOR EACH STATEMENT EXECUTE FUNCTION daybook_only_grows();

DO $$
DECLARE
    needed text;
BEGIN
    FOREACH needed IN ARRAY ARRAY[
        'store', 'store_vectors', 'checkpoints', 'checkpoint_blobs', 'checkpoint_writes'
    ] LOOP
        IF to_regclass(needed) IS NOT NULL THEN  -- no vectors without an index
            EXECUTE format('REVOKE ALL ON %I FROM PUBLIC, atlas_app', needed);
            EXECUTE format(
                'GRANT SELECT, INSERT, UPDATE, DELETE ON %I TO atlas_app', needed
            );
        END IF;
    END LOOP;
END $$;
COMMIT;
