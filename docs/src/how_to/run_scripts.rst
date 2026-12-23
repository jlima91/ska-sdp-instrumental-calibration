How to run the scripts
======================

The ``scripts`` directory of the repository has helper scripts for running the pipeline. Scripts under ``scripts/user`` are meant for anyone running the pipeline. Scripts under ``scripts/dev`` are meant for developers and testers working on the SKA DP HPC cluster.

.. raw:: html

   <details>
   <summary>Scripts in the repository</summary>

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Script
     - Use it to
   * - ``scripts/user/inst.sh``
     - Run any of the INST pipelines locally or as a SLURM job, with log capture, output directory handling, a dask cluster, and optional monitoring. It is self-contained, so it can be downloaded and used on its own. See `Using the inst.sh script`_.
   * - ``scripts/dev/run_inst.sh``
     - Run a git checkout of the pipeline, with its dependencies loaded from the metamodules. It submits ``scripts/user/inst.sh``. See `Using the development code`_.
   * - ``scripts/dev/setup_testdir.sh``
     - Set up a test directory with a clone of the repository, and install extra python packages on top of the metamodules. See `Setting up a test directory`_.
   * - ``scripts/dev/ipy_cluster.py``
     - Start a dask ``LocalCluster`` and keep it running, to be used with ``--dask-scheduler``. See :ref:`Connect to an existing dask cluster <connect-existing-dask-cluster>`.
   * - ``scripts/dev/_utils.sh``
     - Shared bash functions (logging, module and spack loading, and so on) used by the other dev scripts. Not meant to be run directly.
   * - ``scripts/bin/*``
     - Run the pipeline CLIs from the checkout, without installing them. ``scripts/dev/run_inst.sh`` adds this directory to the ``PATH``.

.. raw:: html

   </details>

Using the inst.sh script
^^^^^^^^^^^^^^^^^^^^^^^^

The `scripts/user/inst.sh <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/user/inst.sh>`_ script runs the pipeline through `batchlet <https://developer.skao.int/projects/ska-sdp-exec-batchlet/en/latest/>`_. Compared to calling the pipeline directly, it:

* captures the logs of the script and the pipeline in ``<output-dir>/logs/captured.log``, and mirrors them to the SLURM output file,
* picks a new output directory if the given one already exists (unless ``--reuse-dirs`` is passed),
* starts a dask cluster with ``batchlet``, on all the nodes of the SLURM allocation, and passes it to the pipeline with ``--dask-scheduler``. Pass ``--disable-dask-cluster`` to skip this,
* with ``--enable-monitor``, monitors the resources, and writes the reports to ``<output-dir>/reports``.

The script can run anywhere, as long as the pipeline and ``batchlet`` are in the ``PATH``. Download it with:

.. code-block:: bash

   curl -o inst.sh 'https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/raw/main/scripts/user/inst.sh'
   chmod +x inst.sh

Run ``./inst.sh --help`` for all its options. The measurement sets are passed as positional arguments. To submit a run on the SKA DP HPC cluster:

.. code-block:: bash

   module purge
   module load ska-sdp-spack py-ska-sdp-exec-batchlet py-ska-sdp-instrumental-calibration

   sbatch --nodes 2 ./inst.sh \
       --config /path/to/config.yml \
       --output-dir /path/to/output \
       --enable-monitor \
       /path/to/data.ms

To run it locally, use ``bash ./inst.sh`` instead of ``sbatch``. To run the target calibration or ionospheric pipelines, pass their command with ``--cmd``.

Using the development code
^^^^^^^^^^^^^^^^^^^^^^^^^^

To test a branch of this repository on the SKA DP HPC cluster, the `scripts/dev/run_inst.sh <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/dev/run_inst.sh>`_ script loads the dependencies from the metamodules, and the pipeline from a git checkout.

.. note::

   Do not ``pip install`` the checkout on top of the metamodules. The module loaded packages do not mix well with pip site-packages. ``run_inst.sh`` sets ``PATH`` and ``PYTHONPATH`` to the checkout instead.

1. Clone the repository, and switch to the branch to test:

   .. code-block:: bash

      git clone https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
      cd ska-sdp-instrumental-calibration
      git checkout <branch-name>

2. Edit the configuration section at the top of ``scripts/dev/run_inst.sh`` (input measurement sets, config path, sky models, SLURM partition, number of nodes, and so on).

3. Run it with bash. Never submit ``run_inst.sh`` itself with ``sbatch``:

   .. code-block:: bash

      bash scripts/dev/run_inst.sh

The script prints the full command and asks for confirmation. It then submits ``scripts/user/inst.sh`` with ``sbatch``. The outputs are written to a directory named after ``SCENARIO``, in the current directory.

``run_inst.sh`` can also be changed to:

* load the dependencies from your own spack installation, by replacing the ``load_env_modules`` call with ``load_spack_modules``,
* run without SLURM, by setting ``ENTRYEXEC=('bash')``.

Setting up a test directory
~~~~~~~~~~~~~~~~~~~~~~~~~~~

To also test packages which are not in the metamodules (for example, a branch of a dependency), use `scripts/dev/setup_testdir.sh <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/dev/setup_testdir.sh>`_. It clones this repository into ``./code/inst``, and installs the listed packages with ``uv pip`` into ``./.pip_packages``, using the python of the metamodules. The packages are installed without their dependencies, so they do not replace the packages of the metamodules.

1. Copy ``setup_testdir.sh`` into an empty test directory.
2. Edit ``REPO_REV`` (the branch or commit to clone) and ``UV_PIP_PACKAGES`` at the top of the script.
3. Run it with bash:

   .. code-block:: bash

      bash setup_testdir.sh

At the end, the script prints the lines to add to the ``ENV_SETUP_SCRIPT`` section of ``scripts/dev/run_inst.sh``, so that the installed packages are picked up. The script also links ``./scripts`` to the scripts of the clone, so ``bash scripts/dev/run_inst.sh`` can be run from the test directory as described above.
