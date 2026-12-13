# Institution names from public data

`build_institutions.py` builds `institutions.csv` (name, domain, type, aliases, reserves, source) for the study site's reserved-names table, so nobody can sign up as a school, hospital, company, government or journal that they do not represent.

| Source | Gives | Licence (from the publisher's own page, read 2026-12-13) |
|---|---|---|
| ROR data dump (Zenodo, concept DOI 10.5281/zenodo.6347574) | hospitals, health bodies, companies, governments, research societies, country names | CC0 (the Zenodo record says `cc-zero`; the script stops if that ever changes) |
| NLM `J_Medline.txt` | MEDLINE journal titles and abbreviations | US-government work: "may be freely used or reproduced"; acknowledge NLM as the source |
| DOAJ `/csv` | open-access journal titles, website, alternative title | "The journal-level metadata is available with a CC0 waiver" |
| Wikidata SPARQL | companies with 5,000 or more employees | CC0 |
| `data/institutions_seed.csv` | exam bodies, agencies and big names written by hand (public facts) | ours |

Run by hand: Actions > "Build institution names from public data". Tick "load" to add the new rows to the site database (needs the repository secret `SUPABASE_DB_URL`). The load only adds; it never changes or removes a row that is already there.

Reserving rule: a name reserves only when its letters number 7 or more (6 for journals) and it is not a generic word, so ordinary names such as "mercy" or "hope" stay free. Seed rows always reserve.

**2026-12-13:** aliases are no longer used. The builder may still write an `aliases` column, but every loader ignores it (the site stores an empty list). Look-alike names are caught by the site's own typography fold, so there is nothing to list here.
