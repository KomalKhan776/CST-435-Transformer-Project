-- TrioFormer schema: inputs (hashed prompts), inferences (one row per model call),
-- benchmarks (materialized view aggregating latency by model).
-- Apply it once: paste this whole file into Supabase -> SQL Editor -> Run
-- (or run `python -m db.migrate` with DATABASE_URL set). Safe to run again.

-- 1. inputs: one row per distinct prompt. Only a keyed hash and its size are kept, never the text.
create table if not exists public.inputs (
    id          bigint generated always as identity primary key,
    input_hash  text        not null unique check (input_hash ~ '^[0-9a-f]{64}$'),  -- HMAC-SHA256, hex
    char_count  integer     not null check (char_count >= 0),
    word_count  integer     not null check (word_count >= 0),
    first_seen  timestamptz not null default now(),
    last_seen   timestamptz not null default now(),
    times_seen  integer     not null default 1 check (times_seen >= 1)
);

-- 2. inferences: what each model returned and how long it took on the server.
create table if not exists public.inferences (
    id           bigint generated always as identity primary key,
    input_id     bigint           not null references public.inputs (id) on delete cascade,
    model_name   text             not null,           -- Hugging Face id, or 'handwritten-encoder'
    task         text             not null check (task in ('fill-mask', 'text-generation', 'summarization', 'encoder-attention')),
    output       text             not null,           -- BERT: top tokens + scores; GPT-2: continuation only; T5: summary
    latency_ms   double precision not null check (latency_ms >= 0),  -- server-side inference time, load excluded
    load_ms      double precision not null default 0 check (load_ms >= 0),  -- model load time on a cold start
    cold_start   boolean          not null default false,
    params       jsonb            not null default '{}'::jsonb,       -- top_k / max_new_tokens / seed ...
    app_version  text,
    served_at    timestamptz      not null default now()
);
create index if not exists inferences_model_served_idx on public.inferences (model_name, served_at);
create index if not exists inferences_input_idx on public.inferences (input_id);

-- 3. benchmarks: latency per model, per hour (for charts over time) and all-time (for the summary).
drop materialized view if exists public.benchmarks;
create materialized view public.benchmarks as
select
    model_name,
    case when grouping(date_trunc('hour', served_at)) = 1 then 'all_time' else 'hour' end as bucket_kind,
    date_trunc('hour', served_at)                                          as bucket,   -- null for all_time
    count(*)::integer                                                      as n_calls,
    percentile_cont(0.5)  within group (order by latency_ms)               as median_latency_ms,
    percentile_cont(0.95) within group (order by latency_ms)               as p95_latency_ms,
    avg(latency_ms)                                                        as mean_latency_ms,
    count(*) filter (where cold_start)::integer                            as cold_starts,
    max(served_at)                                                         as last_served_at
from public.inferences
group by grouping sets ((model_name, date_trunc('hour', served_at)), (model_name));

create index if not exists benchmarks_model_idx on public.benchmarks (model_name, bucket_kind, bucket);

-- 4. Access. The FastAPI server writes with the database owner's connection (DATABASE_URL).
-- The public anon key (used by the Streamlit tier in Product 5B) may read ONLY the aggregate view:
-- row level security with no policies means anon/authenticated cannot see raw inferences or inputs.
alter table public.inputs enable row level security;
alter table public.inferences enable row level security;

do $$
begin
    if exists (select 1 from pg_roles where rolname = 'anon') then
        revoke all on public.inputs, public.inferences from anon;
        grant select on public.benchmarks to anon;
    end if;
    if exists (select 1 from pg_roles where rolname = 'authenticated') then
        revoke all on public.inputs, public.inferences from authenticated;
        grant select on public.benchmarks to authenticated;
    end if;
end $$;
