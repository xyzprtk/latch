import io

import jsonutils


def test_json_parser_still_reads_data():
    assert list(jsonutils.JSONLIterator(io.StringIO('{"a": 1}\n'))) == [{"a": 1}]
