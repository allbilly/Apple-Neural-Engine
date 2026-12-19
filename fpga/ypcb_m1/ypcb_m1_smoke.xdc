# YPCB-00338 / XC7K480T: 50 MHz board clock, 12.5 MHz ANE core, LEDs.
set_property PACKAGE_PIN AA28 [get_ports SYS_CLK]
set_property IOSTANDARD LVCMOS18 [get_ports SYS_CLK]
create_clock -name sys_clk -period 20.000 [get_ports SYS_CLK]

# clk_core is SYS_CLK / 4, through BUFG u_bufg.  Constrain the generated clock
# at the ANE/VIO domain so the 12.5 MHz paths are timed as 80 ns.
create_generated_clock -name core_clk -source [get_ports SYS_CLK] -divide_by 4 [get_pins u_bufg/O]

set_property PACKAGE_PIN P30 [get_ports {led[0]}]
set_property PACKAGE_PIN M30 [get_ports {led[1]}]
set_property PACKAGE_PIN N30 [get_ports {led[2]}]
set_property IOSTANDARD LVCMOS18 [get_ports {led[*]}]
set_false_path -to [get_ports {led[*]}]

set_property CONFIG_VOLTAGE 1.8 [current_design]
set_property CFGBVS GND [current_design]
