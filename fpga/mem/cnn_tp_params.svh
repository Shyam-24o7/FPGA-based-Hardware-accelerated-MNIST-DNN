// cnn_tp: cnn design point from model/hw_config.json (written by export.py)
`define B 4
`define DUT_PARAMS .B(4), .C1_POUT(8), .C1_PACK(2), .CONV1_W("mem/cnn_tp_conv1_w.mem"), .CONV1_P("mem/cnn_tp_conv1_p.mem"), .C2_POUT(4), .CONV2_W("mem/cnn_tp_conv2_w.mem"), .CONV2_P("mem/cnn_tp_conv2_p.mem"), .F1_IN(16), .F1_OUT(4), .F1_PACK(2), .FC1_W("mem/cnn_tp_fc1_w.mem"), .FC1_P("mem/cnn_tp_fc1_p.mem"), .F2_IN(16), .F2_OUT(2), .F2_PACK(2), .FC2_W("mem/cnn_tp_fc2_w.mem"), .FC2_P("mem/cnn_tp_fc2_p.mem")
