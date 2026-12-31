How to inspect pipeline outputs
===============================

This guide shows how to check the outputs of an instrumental calibration run: that
the run finished, that the solutions look reasonable, and where the main result is.
Do this after every run, before you apply the solutions to other data.

Related
-------

- :doc:`../reference/pipeline_outputs`: every output file, and the settings that
  turn them on or off
- :doc:`open_h5parm_files`
- :doc:`interpret_qa_diagnostics`
- :doc:`../stage_config`
- :doc:`Quickstart <../cli_usage>`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <../installation>`.
- You have the output folder of a pipeline run. To create one, see
  :doc:`../running_pipeline`, or follow the :ref:`test.ms example <test-ms-example>` if
  you have no data of your own.
- You have a web browser for the QA report, and Python with ``h5py`` or VS Code for
  the ``.h5parm`` files.

Steps
-----

The commands below assume that the run used ``--output output``. Run them in the
folder that contains ``output/``, all in the same terminal.

#. Find the run folder. Each run creates its own, named with the start time. This
   selects the latest one and lists what is in it:

   .. code-block:: bash

      RUN=$(ls -td output/ska_sdp_instrumental_calibration_*/ | head -n 1)
      ls "$RUN"

#. Check that the run finished. The end of the log should show ``FINISH``:

   .. code-block:: bash

      tail "$RUN"/*.log

#. Create the QA report, the quickest way to check the solutions:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --output "$RUN"
      ls "$RUN"/qa-reports/*/index.html

   Open ``index.html`` in a web browser. It has links to the bandpass and delay plots. For
   what each section shows, see :ref:`QA report <qa-report>`.

   For a run in :doc:`SDM mode <../sdm_mode>`, give the SDM instead. The report is created
   for its latest INST run, in ``<sdm>/logs/NN-inst/qa-reports/``:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --sdm-path /path/to/sdm

   For the other options, such as the accepted fit quality, run ``qa-metric --help``.

   .. note::

      Versions up to 2.1.0 have no ``qa-metric`` subcommand, but create the plots during
      the run. Look at the images in ``"$RUN"/plots/`` instead. For what each plot shows,
      see :doc:`../reference/pipeline_outputs`.

#. Open the main result, ``<FIELD>_gaintable.h5parm``, where ``<FIELD>`` is the name
   of the observed sky field. It has the amplitude, phase and weight for every
   station, frequency channel and polarisation:

   .. code-block:: bash

      ls "$RUN"/*_gaintable.h5parm

   To look inside it, see :doc:`open_h5parm_files`.

#. If something looks wrong, check the stages one at a time. The ``gaintables/``
   folder has the solutions from each stage:

   .. code-block:: bash

      ls "$RUN"/gaintables/*/

Verification
------------

The outputs are ready to use if:

- the log shows ``FINISH``
- the run folder contains ``<FIELD>_gaintable.h5parm``
- all stations follow a similar curve in the plots, or you know why one doesn't

If you ran the :ref:`test.ms example <test-ms-example>`, compare your results with
these to see if the run looks normal.

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - Item
     - Expected for ``test.ms``
   * - Data
     - 18 stations, 100 channels (50-124 MHz)
   * - Amplitude
     - XX and YY are close to 1, with more scatter at low frequency
   * - Delay
     - Within about 3 nanoseconds for every station

FAQ
---

**Why is the main result called** ``UNKNOWN_FIELD_gaintable.h5parm`` **?**
   The field name is not set in the input measurement set.

Troubleshooting
---------------

**The** ``gaintables/`` **folder is missing, or** ``qa-metric`` **says "No run metadata found"**
   The run probably used ``--no-export-intermediate-data``. Run the pipeline again without
   it. For ``qa-metric``, also check that ``--output`` is the run folder, not the
   ``output/`` folder that contains it.
