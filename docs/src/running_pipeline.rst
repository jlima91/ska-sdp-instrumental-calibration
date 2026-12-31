How to run the pipeline
=======================

This guide shows how to run the INST pipelines on your own data: on one machine, on a
SLURM cluster, or on a dask cluster that you manage. Use it once the pipeline is
installed and configured, to choose the way of running that suits your data.

The pipelines use `dask <https://docs.dask.org>`_ for their computations. The options
passed to the ``run`` subcommand decide where dask runs.

Related
-------

- :doc:`Quickstart <cli_usage>`, including the :ref:`test.ms example <test-ms-example>`
- :doc:`stage_config`
- :doc:`experimental_pipeline`
- :doc:`sdm_mode`
- :doc:`how_to/verify_pipeline_outputs`
- :doc:`reference/pipeline_outputs`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <installation>`.
- You have a measurement set, and a config file with the path of your sky model. See
  :doc:`stage_config`.

Some methods need more than this. It is listed at the start of each method.

Steps
-----

Choose one of these methods:

.. list-table::
   :header-rows: 1
   :widths: 32 28 40

   * - Method
     - Option
     - When to use
   * - :ref:`1. Local threads <run-local-threads>` (default)
     - none
     - Small datasets, quick tests, debugging.
   * - :ref:`2. Cluster created by the pipeline <run-create-dask-cluster>`
     - ``--create-dask-cluster``
     - Distributed runs on a single machine, or across the nodes of a SLURM allocation,
       without managing a cluster yourself.
   * - :ref:`3. Existing dask cluster <connect-existing-dask-cluster>`
     - ``--dask-scheduler <address>``
     - Full control over the scheduler and workers, or reusing a long-running cluster.
   * - :ref:`4. The inst.sh script <run-inst-sh>`
     - none (separate script)
     - Regular runs, locally or as a SLURM job, with log capture and optional monitoring.
   * - :ref:`5. Development code <run-development-code>`
     - none (separate script)
     - Testing a branch of the repository on the SKA DP HPC cluster.

The examples use ``ska-sdp-instrumental-calibration run``. These accept the same options:

- the ``experimental`` subcommand
- ``ska-sdp-instrumental-target-calibration run``
- ``ska-sdp-instrumental-target-ionospheric run``

.. _run-local-threads:

Method 1: Local threads
~~~~~~~~~~~~~~~~~~~~~~~

Without any dask option, no dask cluster is used. Dask computes the task graph in the
pipeline process, using a thread pool.

Example CLI usage:

.. code-block:: bash

   ska-sdp-instrumental-calibration run \
       --config config.yml \
       --output output \
       /path/to/data.ms

.. _run-create-dask-cluster:

Method 2: Cluster created by the pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``--create-dask-cluster``, the pipeline starts its own dask cluster before the run,
and shuts it down once the run ends.

#. Install the ``dask-cluster`` extra of ``ska-sdp-exec-piper`` in the python environment
   of the pipeline (once). This extra adds the ``ska-sdp-exec-batchlet`` package, which the
   pipeline needs to create the dask cluster. To install it, run:

   .. code-block:: bash

      pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple \
          "ska-sdp-exec-piper[dask-cluster]>=2.3.1"

#. Choose the size of the cluster. Both options are optional: a value which is not given
   is derived from the CPUs available on the node.

   .. list-table::
      :header-rows: 1
      :widths: 35 65

      * - Option
        - Meaning
      * - ``--workers-per-node``
        - Number of dask workers started on each node.
      * - ``--threads-per-worker``
        - Number of threads in each dask worker.

   Each worker gets an equal share of the node's memory as its memory limit.

#. Run the pipeline, on a local machine or inside a SLURM allocation.

   **On a local machine**, a dask ``LocalCluster`` is created. ``--workers-per-node`` is
   the total number of workers:

   .. code-block:: bash

      ska-sdp-instrumental-calibration run \
          --config config.yml \
          --output output \
          --create-dask-cluster \
          --workers-per-node 4 \
          --threads-per-worker 2 \
          /path/to/data.ms

   **Inside a SLURM allocation**, workers are started on every node, so the total number
   of workers is ``--workers-per-node`` times the number of nodes. Save this as
   ``run_inst.sbatch``, and edit the paths:

   .. code-block:: bash

      #!/bin/bash
      #SBATCH --job-name=inst
      #SBATCH --nodes=2
      #SBATCH --time=02:00:00

      # Activate the python environment where the pipeline is installed
      source /path/to/venv/bin/activate

      ska-sdp-instrumental-calibration run \
          --config config.yml \
          --output /path/to/output \
          --create-dask-cluster \
          --workers-per-node 4 \
          --threads-per-worker 8 \
          /path/to/data.ms

   Then submit it:

   .. code-block:: bash

      sbatch run_inst.sbatch

For more settings of the cluster, such as the dashboard address or the memory to keep free
on each node, see the
`batchlet documentation <https://developer.skao.int/projects/ska-sdp-exec-batchlet/en/latest/dask_cluster/index.html#shared-configuration>`_.

.. _connect-existing-dask-cluster:

Method 3: Existing dask cluster
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The pipeline can submit its work to a dask cluster which you start and manage yourself.
This example starts one on your local machine. Run the scheduler and the workers in the
same python environment where the pipeline is installed.

#. Start a dask scheduler. By default, it listens on port ``8786``:

   .. code-block:: bash

      dask scheduler

#. In another terminal, start the workers:

   .. code-block:: bash

      dask worker localhost:8786 --nworkers <NUM_WORKERS> --nthreads <NUM_THREADS>

   For finer control over individual workers, start each worker in a separate terminal.

#. In another terminal, run the pipeline with the address of the scheduler:

   .. code-block:: bash

      ska-sdp-instrumental-calibration run \
          --config config.yml \
          --output output \
          --dask-scheduler localhost:8786 \
          /path/to/data.ms

Instead of steps 1 and 2, you can run `scripts/dev/ipy_cluster.py <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/dev/ipy_cluster.py>`_.
It starts a ``LocalCluster`` and keeps it running until you stop it. The settings are at the
top of the script.

.. _run-inst-sh:

Method 4: The inst.sh script
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`scripts/user/inst.sh <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/user/inst.sh>`_
runs any of the INST pipelines through
`batchlet <https://developer.skao.int/projects/ska-sdp-exec-batchlet/en/latest/>`_.
It captures the logs, starts a dask cluster on all the nodes of the SLURM allocation, and can
monitor the resources. It needs the pipeline and ``batchlet`` in the ``PATH``.

#. Download the script:

   .. code-block:: bash

      curl -o inst.sh 'https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/raw/main/scripts/user/inst.sh'
      chmod +x inst.sh

#. See all its options, and the layout of the output directory:

   .. code-block:: bash

      ./inst.sh --help

#. On the SKA DP HPC cluster, load the modules and submit the run. The measurement sets
   are positional arguments:

   .. code-block:: bash

      module purge
      module load ska-sdp-spack py-ska-sdp-exec-batchlet py-ska-sdp-instrumental-calibration

      sbatch --nodes 2 ./inst.sh \
          --config /path/to/config.yml \
          --output-dir /path/to/output \
          --enable-monitor \
          /path/to/data.ms

   To run it locally, use ``bash ./inst.sh`` instead of ``sbatch --nodes 2 ./inst.sh``.

To run the target calibration or ionospheric pipelines, pass their command with ``--cmd``.

.. _run-development-code:

Method 5: Development code
~~~~~~~~~~~~~~~~~~~~~~~~~~

This method is for developers and testers working on the SKA DP HPC cluster.
`scripts/dev/run_inst.sh <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/dev/run_inst.sh>`_
loads the dependencies from the metamodules, and the pipeline from a git checkout. It then
submits ``scripts/user/inst.sh``.

.. note::

   Do not ``pip install`` the checkout on top of the metamodules. The module loaded
   packages do not mix well with pip site-packages. ``run_inst.sh`` sets ``PATH`` and
   ``PYTHONPATH`` to the checkout instead.

#. Clone the repository, and switch to the branch to test:

   .. code-block:: bash

      git clone https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
      cd ska-sdp-instrumental-calibration
      git checkout <branch-name>

#. Edit the configuration section at the top of ``scripts/dev/run_inst.sh``: input
   measurement sets, config path, sky models, SLURM partition, number of nodes, and so on.

#. Run it with bash. Never submit ``run_inst.sh`` itself with ``sbatch``:

   .. code-block:: bash

      bash scripts/dev/run_inst.sh

#. Check the command that the script prints, and confirm it with ``y``.

The outputs are written to a directory named after ``SCENARIO``, in the current directory. For
the other settings, such as running without SLURM, see the comments in the script.

Test packages which are not in the metamodules
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To also test other packages, for example a branch of a dependency, use
`scripts/dev/setup_testdir.sh <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/scripts/dev/setup_testdir.sh>`_.
It clones this repository, and installs the extra packages next to it, without changing the
metamodules. The steps are at the top of the script. When it is done, add the lines that it
prints to the ``ENV_SETUP_SCRIPT`` section of ``scripts/dev/run_inst.sh``, and run that
script as described above.

.. _dask-performance-report:

Optional: capture a dask performance report
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For benchmarking, the pipeline can capture a
`dask performance report <https://docs.dask.org/en/stable/diagnostics-distributed.html#performance-reports>`_
of the run. It needs a dask cluster, so use it with method 2 or 3.

#. Install the ``dask-report`` extra of ``ska-sdp-exec-piper`` (once). It installs
   ``bokeh``:

   .. code-block:: bash

      pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple \
          "ska-sdp-exec-piper[dask-report]>=2.3.1"

#. Add ``--with-report`` to the run:

   .. code-block:: bash

      ska-sdp-instrumental-calibration run \
          --config config.yml \
          --output output/benchmark \
          --create-dask-cluster \
          --with-report \
          /path/to/data.ms

The report is saved as ``dask_performance_report.html`` in the output directory of the run.
It collects detailed metrics for every task, which adds some overhead. Keep this in mind
when comparing run times.

Verification
------------

The run is complete when the log shows ``FINISH``. The log is:

- for methods 1 to 3, the ``*.log`` file in the run folder
- for methods 4 and 5, ``logs/captured.log`` in the output directory. The pipeline outputs are
  in ``output/``, next to ``logs/``.

To find the run folder, and to check the results, see
:doc:`how_to/verify_pipeline_outputs`.

FAQ
---

**Can I change a setting without editing the config file?**
   Yes, with ``--set <path> <value>``, for example
   ``--set parameters.predict_vis.lsm_csv_path sky_model.csv``. See
   :ref:`change-settings-command-line`.

Troubleshooting
---------------

**The run fails with "Creating a dask cluster requires the 'ska-sdp-exec-batchlet' package"**
   The ``dask-cluster`` extra is not installed. See step 1 of
   :ref:`run-create-dask-cluster`.

**There is no** ``dask_performance_report.html``
   The log has a warning with the reason: either ``bokeh`` is not installed, or the run did
   not use a dask cluster. The pipeline still runs without the report. See
   :ref:`dask-performance-report`.
