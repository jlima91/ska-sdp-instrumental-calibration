How to inspect pipeline outputs
===============================

This guide shows how to check the outputs of an instrumental calibration run: that
the run finished, and where the main result is.
Do this after every run, before you apply the solutions to other data.

Related
-------

- :doc:`../reference/pipeline_outputs`: every output file, and the settings that
  turn them on or off
- :doc:`open_h5parm_files`
- :doc:`create_qa_report`
- :doc:`stage_config`
- :doc:`Quickstart <../cli_usage>`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <../installation>`.
- You have the output folder of a pipeline run. To create one, see
  :doc:`running_pipeline`, or follow the :ref:`test.ms example <test-ms-example>` if
  you have no data of your own.
- You have Python with ``h5py``, or VS Code, for the ``.h5parm`` files.

Steps
-----

The commands below assume that the run used ``--output output``. Run them in the
folder that contains ``output/``, all in the same terminal.

#. Find the run folder. Each run creates its own, named with the start time. This
   selects the latest one and lists what is in it:

   .. code-block:: bash

      RUN=$(ls -td output/ska_sdp_instrumental_calibration_*/ | head -n 1)
      ls "$RUN"

   For what each file and folder is, see :doc:`../reference/pipeline_outputs`.

#. Check that the run finished. The end of the log should show ``FINISH``:

   .. code-block:: bash

      tail "$RUN"/*.log

#. Open the main result, ``<FIELD>_gaintable.h5parm``, where ``<FIELD>`` is the name
   of the observed sky field. It has the amplitude, phase and weight for every
   station, frequency channel and polarisation:

   .. code-block:: bash

      ls "$RUN"/*_gaintable.h5parm

   To look inside it, see :doc:`open_h5parm_files`.

#. Check the quality of the solutions with the QA report. See :doc:`create_qa_report`.

#. If something looks wrong, check the stages one at a time. The ``gaintables/``
   folder has the solutions from each stage:

   .. code-block:: bash

      ls "$RUN"/gaintables/*/

   For what each of these files contains, see :ref:`stage-gaintables`.

FAQ
---

**Why is the main result called** ``UNKNOWN_FIELD_gaintable.h5parm`` **?**
   The field name is not set in the input measurement set.

Troubleshooting
---------------

**The** ``gaintables/`` **folder is missing**
   The run probably used ``--no-export-intermediate-data``. Run the pipeline again without
   it.
