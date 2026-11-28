"""Deduplication: map every sighting to one canonical paper key.

The same paper arrives in different shapes depending on the source:
    hf_daily   arxiv_id="2611.28167"
    arxiv      arxiv_id="http://arxiv.org/abs/2611.28167v2"
    rss/lab    arxiv_id=None, maybe a DOI, sometimes only a title + blog URL
canonical_key() must give all of those the same key when they are the same paper,
and different keys when they are not, because papers.key is the primary key.
"""

import re

from .models import Item


def canonical_key(item: Item) -> str:
    """Return a stable key such as 'arxiv:2611.28167', 'doi:10.1145/...' or 'title:...'."""
    
    if item.arxiv_id:
        arxiv = re.compile(r'\d{4}\.\d{4,5}')
        arxiv_id = arxiv.search(item.arxiv_id)
        if arxiv_id:
            return f'arxiv:{arxiv_id.group()}'
    if item.doi:
        doi_id = re.sub(r'^https?://(dx\.)?doi\.org/', '', item.doi.lower())
        return f'doi:{doi_id}'
    else:
        return 'title:' + ''.join([char for char in item.title.lower() if char.isalnum()])
