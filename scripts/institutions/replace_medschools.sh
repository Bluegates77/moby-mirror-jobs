#!/usr/bin/env bash
# One transaction: removes companies and governments, removes the old medical schools (the hipo list, matched by name),
# adds the registry of medical schools (Wikidata + ROR, with their domains). Refuses if the new list is too small.
# Staff rows, owner-approved rows and seed rows are never touched.
set -euo pipefail
: "${SUPABASE_DB_URL:?}"; : "${INSTITUTIONS_CSV:?}"
SUPABASE_DB_URL="$(printf %s "$SUPABASE_DB_URL" | tr -d '\r\n \t')"
psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 <<SQL
begin;
create temp table _in (name text, domain text, type text, aliases text, reserves text, source text) on commit drop;
\copy _in from '$INSTITUTIONS_CSV' with (format csv, header true)
delete from _in where not (type='academic' and source in ('wikidata-med','ror-med') and domain <> '');
do \$\$ declare n int; begin
  select count(*) into n from _in; if n < 800 then raise exception 'registry too small: %', n; end if; end \$\$;
with d1 as (delete from public.institutions where type in ('corporation','government') and owner_id is null and source <> 'staff' returning 1),
     d2 as (delete from public.institutions where type='academic' and source='hipo' and owner_id is null
              and name ~* 'medic|dental|dentist|orthop|osteopath|health scien|nursing|pharmac|veterinar|physician|surgeon' returning 1)
select (select count(*) from d1) as removed_corp_gov, (select count(*) from d2) as removed_old_med_schools;
with ins as (
  insert into public.institutions (name, domain, type, aliases, reserves, source)
  select i.name, i.domain, 'academic', coalesce(string_to_array(nullif(i.aliases,''),'|'),'{}'), i.reserves='t', i.source from _in i
  where not exists (select 1 from public.institutions x where x.domain=i.domain and x.type='academic')
  on conflict do nothing returning source)
select source, count(*) as added from ins group by source;
commit;
select type, count(*) total from public.institutions group by type order by type;
SQL
