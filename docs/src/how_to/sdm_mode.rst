How to use the SDM mode
=======================

This guide shows how to run the INST pipelines with a **Science Data Model (SDM)**: a shared
directory through which the SDP pipelines exchange data. The pipelines read the sky model
from the SDM, and write their gain tables, logs and QA files to it.

Use it when other pipelines need to find your gain tables, or when the sky model is already
in an SDM. For example, the SKA SDP batch end-to-end pipeline creates an SDM, copies the sky
models into it, and runs the INST pipelines on it.

The SDM mode is turned on with the ``--sdm-path`` option. These are the differences:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Data
     - Without ``--sdm-path``
     - With ``--sdm-path``
   * - Sky model, read by ``predict_vis``
     - ``gleamfile`` or ``lsm_csv_path`` from the config
     - ``<sdm>/sky/<field>/sky_model.csv``
   * - Final gain table, written by ``export_gain_table``
     - ``<output>/<field>_gaintable.h5parm``
     - ``<sdm>/calibration/<purpose>/<field>/gaintable.h5parm``
   * - Logs, config, and QA products: intermediate gain tables, plots, the exported sky
       model, the dask performance report
     - ``<output>/``
     - ``<sdm>/logs/NN-inst/``
   * - Zarr cache of the visibilities, and exported visibilities
     - ``<output>/``
     - ``<output>/`` (unchanged)

Related
-------

- :doc:`running_pipeline`
- :doc:`stage_config`
- :doc:`../pipeline_flow`
- :doc:`../reference/pipeline_outputs`
- :doc:`open_h5parm_files`
- :doc:`create_qa_report`, also for a run in SDM mode

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <../installation>`.
- You have a measurement set and a config file. To create the config file, follow
  :doc:`stage_config`. It does not need a sky model path.
- You have a sky model of the field in the :ref:`SKA LSM format <sky-model-format>`.

Steps
-----

If another pipeline has already created the SDM, with the sky model in it, go to step 3.

#. Find the name of the field. The SDM uses it as a directory name. Run this in the python
   environment of the pipeline:

   .. code-block:: bash

      python -c "from casacore.tables import table; print(table('/path/to/data.ms/FIELD', ack=False).getcol('NAME')[0])"

   If it prints an empty line, use ``UNKNOWN_FIELD``.

#. Create the SDM directory, and copy the sky model into it. Replace ``<field>`` with the
   name from step 1. The file must be called ``sky_model.csv``:

   .. code-block:: bash

      mkdir -p /path/to/sdm/logs /path/to/sdm/calibration "/path/to/sdm/sky/<field>"
      cp /path/to/my_sky_model.csv "/path/to/sdm/sky/<field>/sky_model.csv"

   The SDM now looks like this. The pipeline does not create the ``logs`` directory, so it
   must exist before the run:

   .. code-block:: text

      <sdm>/
      ├── calibration/
      ├── logs/
      └── sky/
          └── <field>/
              └── sky_model.csv

#. Run the pipeline with ``--sdm-path``:

   .. code-block:: bash

      ska-sdp-instrumental-calibration run \
          --config ska_sdp_instrumental_calibration.yaml \
          --output output \
          --sdm-path /path/to/sdm \
          /path/to/data.ms

The target pipelines, and the ``experimental`` subcommand, take the same option.

Verification
------------

Check that the log of the latest run shows ``FINISH``, and that the gain table is in the
SDM:

.. code-block:: bash

   LOGS=$(ls -td /path/to/sdm/logs/*-inst/ | head -n 1)
   tail "$LOGS"/*.log
   ls /path/to/sdm/calibration/*/*/

Every run gets its own ``logs/NN-inst/`` directory, where ``NN`` is the next free number. It
holds the log, the settings and the QA files, with the same names as in a normal run folder.
For the full layout, see :ref:`sdm-folder-structure`.

The location of the final gain table depends on the pipeline. Another run of the same
pipeline on the same field replaces it:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Pipeline
     - Gain table in the SDM
   * - Calibrator (bandpass)
     - ``calibration/bandpass/<field>/gaintable.h5parm``
   * - Target complex gain
     - ``calibration/gains/<field>/gaintable.h5parm``
   * - Target ionospheric
     - ``calibration/ionosphere/<field>/gaintable.h5parm``

To change the name of the gain table file, set ``file_name`` in ``export_gain_table``. The
default is ``gaintable``.

FAQ
---

**Are** ``gleamfile`` **and** ``lsm_csv_path`` **used?**
   No, they are ignored in SDM mode, even if they are set in the config file.

**Is the field name the same as the** ``field_id`` **parameter?**
   No. The SDM paths use the ``NAME`` in the first row of the ``FIELD`` table of the
   measurement set. The ``field_id`` parameter of ``load_data`` is the index of the field to
   read from the measurement set.

**Do I still need** ``--output`` **?**
   The visibility cache and the exported visibilities are still written there. Without the
   option, they go to ``./output``.

Troubleshooting
---------------

**"Provided SDM path ... does not exist"**
   The directory given with ``--sdm-path`` does not exist. Check the path, or create the SDM
   as in step 2.

**"No such file or directory: '<sdm>/logs'"**
   The SDM has no ``logs`` directory. Create it with ``mkdir /path/to/sdm/logs``.

**"Cannot open csv file <sdm>/sky/<field>/sky_model.csv"**
   The sky model is not in the place shown in the message. Check that the directory has
   the name of the field, and that the file is called ``sky_model.csv``.
