"""Probe from GitHub's machines: can we reach the metadata services of WHO IRIS, CDC Stacks, OAPEN and DOAB, and what do they say about licences? Prints status and a short sample of each answer."""
import urllib.request, re
UA = {'User-Agent': 'moby-open-access-check (public open-access collections)'}
for name, u in [('WHO IRIS identify', 'https://iris.who.int/oai/request?verb=Identify'), ('WHO IRIS records', 'https://iris.who.int/oai/request?verb=ListRecords&metadataPrefix=oai_dc'), ('OAPEN identify', 'https://library.oapen.org/oai/request?verb=Identify'), ('OAPEN records', 'https://library.oapen.org/oai/request?verb=ListRecords&metadataPrefix=oai_dc'), ('DOAB identify', 'https://directory.doabooks.org/oai/request?verb=Identify'), ('DOAB records', 'https://directory.doabooks.org/oai/request?verb=ListRecords&metadataPrefix=oai_dc'), ('CDC Stacks', 'https://stacks.cdc.gov/api/search?q=*&rows=1'), ('CDC Stacks home', 'https://stacks.cdc.gov/')]:
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40) as r:
            b = r.read(400000).decode('utf-8', 'replace'); rights = re.findall(r'<dc:rights>([^<]{0,120})', b)[:4]; tok = re.findall(r'completeListSize="?(\d+)', b)[:1]
            print(name, r.status, len(b), 'rights', rights, 'listSize', tok, flush=True)
    except Exception as e: print(name, 'ERR', type(e).__name__, str(e)[:80], flush=True)
