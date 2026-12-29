How to reorder the stages (experimental)
========================================

This guide shows how to run the stages of the instrumental calibration pipeline in your
own order, and how to run a stage more than once. Use it to try out other calibration
strategies. For normal runs, use the ``run`` subcommand, which runs the stages in the
default order described in :doc:`pipeline_flow`.

The order is set in the config file, and used by the ``experimental`` subcommand. The
target pipelines do not have this subcommand.

Related
-------

- :doc:`pipeline_flow`: what each stage does, and the default order
- :doc:`stage_config`
- :doc:`reference/stage_parameters`
- :doc:`running_pipeline`: ``experimental`` accepts the same options as ``run``
- :doc:`how_to/verify_pipeline_outputs`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <installation>`.
- You have a measurement set, and a config file with the path of your sky model. To create
  the config file, follow :doc:`stage_config`.

Steps
-----

#. In the config file, list the stages in the order you want, under
   ``global_parameters.experimental.pipeline``. End each name with ``: {}``. To run a stage
   more than once, list it again:

   .. code-block:: yaml

      global_parameters:
        experimental:
          pipeline:
            - load_data: {}
            - predict_vis: {}
            - bandpass_calibration: {}
            - delay_calibration: {}
            - generate_channel_rm: {}
            - delay_calibration: {}
            - export_gain_table: {}

   Only the listed stages run. The ``pipeline`` section at the end of the config file is
   ignored.

   .. warning::

      The order is not checked before the run. ``load_data`` must be the first stage, and
      ``predict_vis`` must come before any stage that solves for gains.

#. Set the parameters of the stages. A stage with ``{}`` uses its section under
   ``parameters``. To give other values to one entry of the list, write them in the entry:

   .. code-block:: yaml

            - generate_channel_rm:
                run_solver_config:
                  solver: normal_equations
                  niter: 30

   .. warning::

      An entry with parameters replaces the ``parameters`` section of that stage; the two
      are not merged. Anything that you leave out gets its default value. For example, if
      you write parameters in the ``predict_vis`` entry, include the sky model path there
      too.

#. Run the pipeline with the ``experimental`` subcommand:

   .. code-block:: bash

      ska-sdp-instrumental-calibration experimental \
          --config config/ska_sdp_instrumental_calibration.yaml \
          --output output \
          /path/to/data.ms

Change a repeated stage from the command line
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every stage in a run needs its own name. The first occurrence of a stage keeps its name,
and the later ones get a number, counted from 1. In the example above, the two delay stages
are ``delay_calibration`` and ``delay_calibration_1``.

Use the numbered name with ``--set``:

.. code-block:: bash

   ska-sdp-instrumental-calibration experimental \
       --config config/ska_sdp_instrumental_calibration.yaml \
       --set parameters.delay_calibration_1.oversample 16 \
       --output output \
       /path/to/data.ms

Which value is used
~~~~~~~~~~~~~~~~~~~

If a parameter is set in more than one place, the first of these is used:

#. the ``--set`` option
#. the entry of the stage in ``global_parameters.experimental.pipeline``
#. the section of the stage under ``parameters``, only if the entry is ``{}``
#. the default value of the stage

A repeated stage with ``{}`` uses the section with the original name: here,
``delay_calibration_1`` uses ``parameters.delay_calibration``.

Verification
------------

Check that the log lists the stages in your order, and that the run finished:

.. code-block:: bash

   RUN=$(ls -td output/ska_sdp_instrumental_calibration_*/ | head -n 1)
   grep -E "Selected stages to run|FINISH" "$RUN"/*.log

For the example above, the log shows:

.. code-block:: text

   Selected stages to run: load_data, predict_vis, bandpass_calibration, delay_calibration, generate_channel_rm, delay_calibration_1, export_gain_table

The parameters used by each stage, including the repeated ones, are in ``*.config.yaml`` in
the run folder.

FAQ
---

**How are the output files of a repeated stage named?**
   With the same kind of number, so they do not overwrite each other. For example, the
   second delay stage writes ``delay_1.gaintable.h5parm``, next to
   ``delay.gaintable.h5parm``.

**Do I need to list** ``export_gain_table`` **?**
   Yes, if you want the main result, ``<FIELD>_gaintable.h5parm``. Stages which are not
   listed do not run.

**Is there an example config file?**
   Yes, `calibrator_inst_experimental.yml <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/configs/calibrator_inst_experimental.yml>`_.
   Use it only as a reference: it has no sky model path.

Troubleshooting
---------------

**The stages run in the default order**
   Check that you used ``experimental``, not ``run``, and that you passed ``--config``. If
   the log says "No stage reordering provided", the list under
   ``global_parameters.experimental.pipeline`` is empty.

**"KeyError" with the name of a stage**
   The stage name in the list is misspelled. For the names, see
   :doc:`reference/stage_parameters`.

**"'str' object has no attribute 'items'"**
   An entry in the list has no ``: {}`` after the stage name.

**"vis not present in upstream-output"**
   ``load_data`` is not the first stage.

**"modelvis not present in upstream-output"**
   A stage which needs the model visibilities is listed before ``predict_vis``.

**"No GSM components provided"**
   ``predict_vis`` has no sky model. If its entry in the list has parameters, add
   ``lsm_csv_path`` or ``gleamfile`` to the entry.

**StageNotFoundException**
   The stage name in ``--set`` is misspelled, or is not in your list. A listed stage can
   also cause this error if it has ``{}`` and no section under ``parameters``.
