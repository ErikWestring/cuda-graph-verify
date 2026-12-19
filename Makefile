.PHONY: check test audit semgrep publish-gate publish-check publish-review
check:
	nice -n 19 ./check.sh
# Registry rules are fetched from semgrep.dev, so this runs by hand, not in the gate.
semgrep:
	uvx --from semgrep==1.186.0 semgrep --config p/python --config p/secrets --severity ERROR --error \
		--metrics off --disable-version-check src scripts tests
test:
	uv run pytest -q -m "not gpu"

publish-gate:
	for group in tree docs config format; do uv run python scripts/publish_check.py $$group --no-external || exit 1; done

publish-check:
	uv run python scripts/publish_check.py all

publish-review:
	uv run python scripts/publish_check.py llm

audit:
	uv run python scripts/audit_readme.py
