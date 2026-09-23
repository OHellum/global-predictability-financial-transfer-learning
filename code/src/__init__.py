"""Replication package for the paper's main empirical exhibits.

Three entry points sit beside
this `src/`, and run in order:

    build_data.py     WRDS -> Data/{Raw,Train,Test,DesignMatrices,HelperData}
    fit_models.py     panels -> Data/Models
    make_exhibits.py  models -> Results/{Figures,Tables}

Each stage skips what is already on disk, so all three are resumable.

Data and Results are the one thing kept outside. Both default to siblings of this project directory and are located
relative to it rather than to the working directory, so the entry points run
from anywhere; GLM_DATA_DIR and GLM_RESULTS_DIR override. See config.py.
"""
