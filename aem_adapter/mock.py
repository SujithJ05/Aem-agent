from typing import List, Dict, Any
from .base import AEMAdapter, Issue


class MockAEMAdapter(AEMAdapter):
    """
    Fake AEM backend for local development. Returns realistic-looking
    issues and page content without needing a real AEM instance.

    Swap this for a RealAEMAdapter once your client's environment is
    provisioned — nothing else in the codebase needs to change, because
    everything else only ever talks to the AEMAdapter interface, never
    to this class directly.
    """

    def __init__(self):
        self._issues = [
            Issue(
                issue_id="ISSUE-001",
                site="client-main-site",
                path="/content/client-main-site/en/services",
                issue_type="broken_link",
                detail="Link to /en/old-pricing returns 404",
                evidence={"broken_url": "/en/old-pricing", "found_in": "nav"},
            ),
            Issue(
                issue_id="ISSUE-002",
                site="client-main-site",
                path="/content/client-main-site/en/blog/hiring-tips",
                issue_type="missing_meta_description",
                detail="Page has no SEO meta description",
                evidence={},
            ),
            Issue(
                issue_id="ISSUE-003",
                site="client-main-site",
                path="/content/client-main-site/en/about",
                issue_type="broken_link",
                detail="Link to https://oldpartner.example.com returns 404",
                evidence={"broken_url": "https://oldpartner.example.com", "found_in": "footer"},
            ),
        ]

        self._pages: Dict[str, Dict[str, Any]] = {
            "/content/client-main-site/en/blog/hiring-tips": {
                "title": "5 Hiring Tips for Startups",
                "body": (
                    "Hiring the first ten employees at a startup is one of the "
                    "highest-leverage things a founder does. Here's what we've "
                    "learned scaling from 2 to 40 people..."
                ),
                "meta_description": "",
            }
        }

        # Sample "known-good" sitemap used to resolve broken links. A real
        # adapter would pull this from AEM's sitemap/page index; the mock
        # just hand-writes a plausible one.
        self._valid_pages: Dict[str, List[Dict[str, Any]]] = {
            "client-main-site": [
                {
                    "path": "/content/client-main-site/en/services",
                    "url": "/en/services",
                    "title": "Our Services",
                },
                {
                    "path": "/content/client-main-site/en/pricing",
                    "url": "/en/pricing",
                    "title": "Pricing",
                },
                {
                    "path": "/content/client-main-site/en/about",
                    "url": "/en/about",
                    "title": "About Us",
                },
                {
                    "path": "/content/client-main-site/en/partners",
                    "url": "/en/partners",
                    "title": "Our Partners",
                },
                {
                    "path": "/content/client-main-site/en/blog/hiring-tips",
                    "url": "/en/blog/hiring-tips",
                    "title": "5 Hiring Tips for Startups",
                },
            ]
        }

    def get_issues(self, site: str) -> List[Issue]:
        return [i for i in self._issues if i.site == site]

    def get_page_content(self, site: str, path: str) -> Dict[str, Any]:
        return self._pages.get(path, {})

    # Which issue_type a given field corresponds to, for the sole
    # purpose of knowing which issue(s) a write to that field resolves.
    # This is the reverse of the field_name each fix strategy in
    # agent/graph.py attaches to its FixProposal.
    _FIELD_TO_ISSUE_TYPE = {
        "broken_url": "broken_link",
        "meta_description": "missing_meta_description",
    }

    def get_valid_pages(self, site: str) -> List[Dict[str, Any]]:
        return self._valid_pages.get(site, [])

    def update_field(self, site: str, path: str, field_name: str, value: str) -> bool:
        """
        Writes the value AND makes the mock stop misreporting what it
        just fixed -- a real AEM Link Checker/SEO panel wouldn't keep
        flagging a link once it re-crawls and finds it resolves, or a
        page once its meta description is no longer empty. Without this,
        every run would re-detect and re-process issues this same
        adapter instance already resolved.

        Known limitation: update_field's signature carries no issue_id,
        only (path, field_name, value) -- so if a page ever had two
        issues of the same issue_type (e.g. two separate broken links),
        fixing one would incorrectly resolve both. Not reachable with
        today's sample data (never more than one issue per issue_type
        per page), but worth knowing if the sample data grows.
        """
        print(f"    [MOCK WRITE] {path} -> {field_name} = {value!r}")
        self._pages.setdefault(path, {})[field_name] = value

        resolved_issue_type = self._FIELD_TO_ISSUE_TYPE.get(field_name)
        if resolved_issue_type:
            self._issues = [
                i for i in self._issues
                if not (i.site == site and i.path == path and i.issue_type == resolved_issue_type)
            ]
        return True

    def trigger_replication(self, site: str, path: str) -> bool:
        print(f"    [MOCK REPLICATE] {path} pushed to Publish")
        return True

    def create_page(self, site: str, path: str, content: Dict[str, Any]) -> bool:
        """
        Creates a brand-new page in the mock's _pages store. Deliberately
        does NOT touch _issues, unlike update_field() -- creating a page
        isn't "resolving" a detected issue the way writing a corrected
        field is; the fix and generation pipelines are parallel, not
        connected (see agent/generation.py), and this mock's issue-
        resolving realism for one must not leak into the other.
        """
        print(f"    [MOCK CREATE PAGE] {path} ({site}) <- {content!r}")
        self._pages[path] = dict(content)
        return True
