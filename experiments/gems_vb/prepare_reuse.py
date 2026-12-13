"""Expose numerical updates on a retained native LP for the reuse experiment."""

import argparse
from pathlib import Path

from instrument import replace


def prepare(native, output):
    text = native.read_text()
    anchor = "    const int warmups = std::atoi(argv[2]), repeats = std::atoi(argv[3]);"
    text = replace(text, anchor, anchor + '''
    FILE *updates = nullptr;
    if (const char *path = std::getenv("GEMS_VB_UPDATES")) {
        updates = std::fopen(path, "rb");
        int shape[2];
        if (!updates || std::fread(shape, sizeof(int), 2, updates) != 2 ||
            shape[0] != problem->num_variables || shape[1] != problem->num_constraints || warmups != 0) return 4;
    }
''')
    anchor = "    for (int i = -warmups; i < repeats; ++i) {"
    text = replace(text, anchor, anchor + '''
        if (updates) {
            const auto update_start = Clock::now();
            const size_t n = problem->num_variables, m = problem->num_constraints;
            if (std::fread(problem->objective_vector, sizeof(double), n, updates) != n ||
                std::fread(problem->constraint_lower_bound, sizeof(double), m, updates) != m ||
                std::fread(problem->constraint_upper_bound, sizeof(double), m, updates) != m) return 4;
            std::fprintf(stderr, "GEMS_REUSE_UPDATE,%d,%.9f\\n", i, ms(update_start));
        }
''')
    text = replace(text,"    lp_problem_free(problem);","    if (updates) std::fclose(updates);\n    lp_problem_free(problem);")
    output.write_text(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    prepare(a.native,a.output)
