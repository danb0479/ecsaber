"""Exercise EvilUpdate's production output block with a recording Increment.

Compiles a small C++ fixture rather than requiring a configured IFS build.
Checks the actual writer configuration, one-based filenames, opt-out, and
forwarding of signed h_i values without ensemble weights or squaring.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


PATCH = Path(__file__).resolve().parents[1]


class EcvRitzOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if compiler is None:
            raise unittest.SkipTest("C++ compiler required")
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        header = (PATCH / "src/oops/runs/EvilUpdate.h").read_text()
        output = re.search(r"      if \(writeECVRitz\) \{.*?\n      \}",
                           header, re.S).group()
        source = r'''
#include <cassert>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>
namespace eckit {
struct LocalConfiguration {
  std::map<std::string, std::string> strings;
  std::map<std::string, bool> bools;
  void set(const std::string &key, const std::string &value) { strings[key] = value; }
  void set(const std::string &key, bool value) { bools[key] = value; }
  std::string getString(const std::string &key) const { return strings.at(key); }
};
}
struct Log { static std::ostream &info() { return std::cout; } };
struct Increment {
  std::vector<double> values{-2.3e-9, 0.0, 5.7e-9};
  mutable int writes = 0;
  mutable eckit::LocalConfiguration saved;
  mutable std::vector<double> writtenValues;
  void write(const eckit::LocalConfiguration &conf) const {
    ++writes;
    saved = conf;
    writtenValues = values;
  }
};
struct State {
  Increment h;
  int first() const { return 0; }
  Increment &operator[](int index) { assert(index == 0); return h; }
};
struct ControlIncrement {
  State value;
  State &state() { return value; }
};
void check(size_t iiter, bool writeECVRitz) {
  std::unique_ptr<ControlIncrement> ritzHatPrimal(new ControlIncrement);
  eckit::LocalConfiguration varRedConfTemplate;
  varRedConfTemplate.set("window_length", std::string("PT12H"));
  std::vector<double> evals(iiter + 1, 10.0);
''' + output + r'''
  const auto &h = ritzHatPrimal->state().h;
  assert(h.writes == (writeECVRitz ? 1 : 0));
  if (writeECVRitz) {
    assert(h.saved.strings.at("filename") ==
           "EVIL_ritz_h_" + std::to_string(iiter + 1) + ".grib");
    assert(h.saved.strings.at("window_length") == "PT12H");
    assert(h.saved.bools.at("ecv_only"));
    assert(!h.saved.bools.at("poolIO"));
    assert(h.writtenValues == h.values);
  }
}
int main() {
  check(0, true);
  check(17, true);
  check(49, true);
  check(0, false);
}
'''
        path = root / "check.cc"
        path.write_text(source)
        cls.binary = root / "check"
        subprocess.run([compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                        str(path), "-o", str(cls.binary)], cwd=root, check=True,
                       capture_output=True, text=True)

    def test_physical_ritz_writer_contract(self):
        result = subprocess.run([str(self.binary)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for index in (1, 18, 50):
            self.assertIn(f"ECV_EVIL_ritz_h_{index}.grib", result.stdout)


if __name__ == "__main__":
    unittest.main()
