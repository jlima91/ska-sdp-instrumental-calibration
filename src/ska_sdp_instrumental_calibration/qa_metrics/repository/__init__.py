"""
Repository of the QA report: the run manifest, in which the stages record
the products of a run, and the writers, lookups and readers of those
products.

``manifest_schema``, ``run_manifest``, ``field_metadata``
    Schema of the run manifest, the manifest of a run and its records for
    one field.
``metadata``
    Looks up the stations, their positions and the measurement sets of a
    field.
``refant``
    Looks up the reference antenna of a calibration stage.
``gaintable``
    Looks up the final, bandpass and delay gaintables of a field and
    reads them.
``delaytable``
    Looks up the delay tables of a field and reads them.
``pre_flagging``
    Writes the pre-flagging data file of a measurement set, and looks up
    and reads those of a field.
``gain_fits``
    Writes the curve fits produced by gain flagging to a Zarr store, and
    looks up and reads those of a field.

A lookup returns an empty list where a product with one path per
measurement set is not recorded: its reader raises a ``RunMetadataError``
for it. A missing single product, such as the final gaintable, is raised
by its lookup, as are the delay gaintables and gain fits, looked up only
for the plots. The lookups of :mod:`.metadata` and :mod:`.refant` return
None where nothing is recorded: :mod:`..service.metadata_summary` and the
plot services raise for what they need.
"""
