import json

from eval.viewer import problem_url, render
from judge.verdict import score


def test_urls():
    assert problem_url("abc397_a") == "https://atcoder.jp/contests/abc397/tasks/abc397_a"
    assert problem_url("cf_2063_A") == "https://codeforces.com/contest/2063/problem/A"
    assert problem_url("cc_00_0001") is None


def test_text_cannot_break_out_of_the_data_block():
    nasty = "</script><script>alert(1)</script>"
    page = render({"runs": [], "problems": {"x": {"statement": nasty}}})
    assert nasty not in page
    start = page.index('id="data">') + len('id="data">')
    blob = page[start:page.index("</script>", start)]
    assert json.loads(blob)["problems"]["x"]["statement"] == nasty


def test_detail_lists_each_test_only_when_asked():
    out = "\n".join([json.dumps({"compile_ok": True, "log": ""}),
                     json.dumps({"status": "OK", "ms": 3, "stdout": "2\n"}),
                     json.dumps({"status": "OK", "ms": 4, "stdout": "9\n"})])
    tests = [{"input": "1", "output": "2"}, {"input": "2", "output": "3"}]
    assert "per_test" not in score(out, tests)
    detail = score(out, tests, detail=True)
    assert [t["verdict"] for t in detail["per_test"]] == ["AC", "WA"]
    assert detail["per_test"][1]["output"] == "9\n"
