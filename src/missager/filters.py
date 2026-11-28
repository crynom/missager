"""Which lab blog posts count as research worth a card.

Lab feeds mix papers with product launches, customer stories and policy posts.
Measured on 2026-11-28:
    openai           1430 posts; last 200 tagged Company 30, Product 23, Startup 19,
                     Global Affairs 15, Research 12, Safety 11, Security 10,
                     Engineering 5, Publication 5, Science 4 ... and 56 untagged
    deepmind         never tagged (mix of research, model launches like "Genie 4 is now available")
    google_research  tagged, e.g. "Generative AI", "Algorithms & Theory", "Quantum"
    meta_ai          tagged "AI Research" plus "ML Applications", "Security & Privacy"
    anthropic        scraped: title and link only, no tags or summary
"""


def is_research(post: dict) -> bool:
    """post keys: lab (str), title (str), tags (list[str]), summary (str), link (str),
    has_paper_link (bool: the post links an arXiv paper or a DOI).
    Return True to keep the post as a card."""
    
    if post['has_paper_link']:
        return True
    
    match post['lab']:

        case 'openai':
            accepted_tags = {
                'Research',
                'Publication',
                'Security',
                'Science',
                'Applied AI',
                'Engineering',
                'Safety',
                'Safety & Alignment'
            } 
            return bool(set(post['tags']) & accepted_tags)
    
        case 'google_research':
            return True
        
        case 'meta_ai':
            return True

        case 'deepmind':
            return True

        case 'anthropic':
            return True

        case _:
            return True
