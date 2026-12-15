-- Supabase Postgres schema for EM-Wave S11 Tumor Detection
-- Run this in your Supabase Dashboard -> SQL Editor.

create table if not exists public.predictions (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  mode text not null check (mode in ('single_point', 'full_sweep', 'csv_sweep', 'manual_single_point', 'manual_sweep')),
  summary text not null,
  frequency_ghz double precision,
  s11_db double precision,
  preferred_model text not null,
  consensus_label integer not null check (consensus_label in (0, 1)),
  consensus_class text not null check (consensus_class in ('without_tumor', 'with_tumor')),
  mean_tumor_probability double precision not null,
  model_outputs jsonb not null
);

create index if not exists idx_predictions_created_at
  on public.predictions (created_at desc);

create table if not exists public.custom_sweeps (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  sweep_name text not null,
  num_points integer not null check (num_points >= 2),
  primary_dip_freq_ghz double precision,
  primary_dip_s11_db double precision,
  consensus_label integer not null check (consensus_label in (0, 1)),
  points jsonb not null
);

create index if not exists idx_custom_sweeps_created_at
  on public.custom_sweeps (created_at desc);

-- Enable Row Level Security on all public tables.
-- No anon/authenticated policies are granted because FastAPI accesses these tables
-- strictly server-side using SUPABASE_SERVICE_ROLE_KEY.
alter table public.predictions enable row level security;
alter table public.custom_sweeps enable row level security;
