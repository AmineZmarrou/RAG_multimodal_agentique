CREATE TABLE IF NOT EXISTS public.maintidoc_users (
    login text PRIMARY KEY CHECK (login ~ '^[a-z0-9_.-]{3,64}$'),
    password_hash text NOT NULL,
    role text NOT NULL CHECK (role IN ('technicien', 'responsable')),
    active boolean NOT NULL DEFAULT true,
    revision bigint NOT NULL DEFAULT 1,
    failures integer NOT NULL DEFAULT 0,
    locked_until timestamptz
);
