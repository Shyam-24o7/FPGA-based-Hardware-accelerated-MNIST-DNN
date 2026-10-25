// cnn: cnn design point from model/hw_config.json (written by export.py)
`define B 1
`define DUT_PARAMS .B(1), .C1_POUT(16), .CONV1_W("mem/cnn_conv1_w.mem"), .CONV1_P("mem/cnn_conv1_p.mem"), .C2_POUT(8), .CONV2_W("mem/cnn_conv2_w.mem"), .CONV2_P("mem/cnn_conv2_p.mem"), .F1_IN(16), .F1_OUT(16), .FC1_W("mem/cnn_fc1_w.mem"), .FC1_P("mem/cnn_fc1_p.mem"), .F2_IN(16), .F2_OUT(10), .FC2_W("mem/cnn_fc2_w.mem"), .FC2_P("mem/cnn_fc2_p.mem")
