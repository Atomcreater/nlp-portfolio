"""Run HTTP smoke tests against a running inference server."""
import argparse
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def send(base, path, body=None):
    raw = None if body is None else json.dumps(body).encode()
    request = Request(base + path, data=raw, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(request, timeout=3)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    until = time.monotonic() + 40
    while True:
        try:
            status, health = send(base, "/health")
            if status == 200 and health == {"status": "ready", "model": "bert-tiny-sst2"}:
                break
        except (URLError, TimeoutError, ConnectionError):
            pass
        if time.monotonic() >= until:
            raise SystemExit("Service did not become ready.")
        time.sleep(0.5)

    results = [{"case": "ready", "status": status, "response": health}]
    cases = (
        ("positive", {"text": "An excellent film that I loved."}, 200, "POSITIVE"),
        ("negative", {"text": "A horrible, boring waste of time."}, 200, "NEGATIVE"),
        ("blank", {"text": "  "}, 422, None),
        ("missing", {}, 422, None),
        ("invalid_type", {"text": 12}, 422, None),
        ("character_limit", {"text": "x" * 2001}, 422, None),
        ("token_limit", {"text": "movie " * 70}, 422, None),
    )
    for name, body, expected_status, label in cases:
        status, response = send(base, "/predict", body)
        assert status == expected_status, (name, status, response)
        row = {"case": name, "status": status}
        if label:
            assert response["label"] == label and response["model"] == "bert-tiny-sst2", response
            assert 0.5 <= response["confidence"] <= 1, response
            row["response"] = response
        results.append(row)

    status, schema = send(base, "/openapi.json")
    assert status == 200 and {"/health", "/predict"} <= schema["paths"].keys()
    results.append({"case": "openapi", "status": status})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
