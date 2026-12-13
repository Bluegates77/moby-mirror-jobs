#!/usr/bin/env bash
# Loads institutions.csv (built by moby-mirror-jobs/scripts/institutions/build_institutions.py from public data) into public.institutions.
# Adds new rows only: never changes or removes a row that is already there (staff entries, owner claims, earlier imports).
#   SUPABASE_DB_URL   the session-pooler connection string (kept as a secret in GitHub, never in the repository)
#   INSTITUTIONS_CSV  path to the csv
set -euo pipefail
: "${SUPABASE_DB_URL:?SUPABASE_DB_URL is not set}"; : "${INSTITUTIONS_CSV:?INSTITUTIONS_CSV is not set}"
SUPABASE_DB_URL="$(printf %s "$SUPABASE_DB_URL" | tr -d '\r\n \t')"   # a secret pasted with a trailing line break would read as database "postgres<newline>"
psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 <<SQL
begin;
create temp table _inst_in (name text, domain text, type text, aliases text, reserves text, source text) on commit drop;
\copy _inst_in from '$INSTITUTIONS_CSV' with (format csv, header true)
with ins as (
  insert into public.institutions (name, domain, type, aliases, reserves, source)
  select i.name, case when i.domain <> '' and not exists (select 1 from public.institutions x where x.domain = i.domain and x.type = i.type) then i.domain end, i.type, coalesce(string_to_array(nullif(i.aliases, ''), '|'), '{}'), i.reserves = 't', i.source from _inst_in i
  where i.type in ('hospital','healthcare','corporation','government','journal','science')
  on conflict do nothing returning type
)
select type, count(*) as added from ins group by type order by type;
commit;
select type, count(*) as total, count(*) filter (where reserves) as reserving from public.institutions group by type order by type;
SQL
