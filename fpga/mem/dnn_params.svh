// dnn: dnn design point from model/hw_config.json (written by export.py)
`define B 1
`define DUT_PARAMS .B(1), .P1_IN(16), .P1_OUT(32), .FC1_W("mem/dnn_fc1_w.mem"), .FC1_P("mem/dnn_fc1_p.mem"), .P2_IN(16), .P2_OUT(16), .FC2_W("mem/dnn_fc2_w.mem"), .FC2_P("mem/dnn_fc2_p.mem"), .P3_IN(16), .P3_OUT(10), .FC3_W("mem/dnn_fc3_w.mem"), .FC3_P("mem/dnn_fc3_p.mem")
