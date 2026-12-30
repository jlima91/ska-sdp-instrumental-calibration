from ska_sdp_piper.piper import ConfigurableStage

from .msv2_calibration import predict_visibilities

predict_vis_stage = ConfigurableStage(name="predict_vis")(predict_visibilities)
