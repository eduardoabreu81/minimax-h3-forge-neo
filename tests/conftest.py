"""The suite runs on Python 3.10 too (forge-release uses the system Python): unittest.TestCase.enterContext arrived in
3.11, so older Pythons get the same thing, the context entered and its exit added as a cleanup."""

import unittest

if not hasattr(unittest.TestCase, "enterContext"):
    def enterContext(self, manager):
        result = type(manager).__enter__(manager)
        self.addCleanup(type(manager).__exit__, manager, None, None, None)
        return result

    unittest.TestCase.enterContext = enterContext
