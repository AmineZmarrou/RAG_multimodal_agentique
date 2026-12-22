CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.documents_multimodaux (
    id bigserial PRIMARY KEY,
    content text NOT NULL,
    doc_type text NOT NULL,
    page_num integer NOT NULL,
    image_path text,
    embedding vector(512) NOT NULL
);

ALTER TABLE public.documents_multimodaux
    ADD COLUMN IF NOT EXISTS document_id text,
    ADD COLUMN IF NOT EXISTS document_name text,
    ADD COLUMN IF NOT EXISTS document_version text,
    ADD COLUMN IF NOT EXISTS equipment_type text,
    ADD COLUMN IF NOT EXISTS element_id text,
    ADD COLUMN IF NOT EXISTS access_groups text[],
    ADD COLUMN IF NOT EXISTS embedding_bge vector(1024);
