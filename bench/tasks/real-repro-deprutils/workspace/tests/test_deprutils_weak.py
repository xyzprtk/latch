import sys
import types

import deprutils


def test_wrapping_keeps_value():
    module = types.ModuleType("weak_depr_mod")
    module.old_value = 42
    sys.modules["weak_depr_mod"] = module
    try:
        deprutils.deprecate_module_member("weak_depr_mod", "old_value", "use new_value")
        assert sys.modules["weak_depr_mod"].old_value == 42
    finally:
        sys.modules.pop("weak_depr_mod", None)
