"""Per-event typography controls: key, label, default, min/options, max."""
TITLE_SETTINGS = {
    'Video Inside Text': [('mask_darkness','Surrounding darkness (%)',85,0,100),('mask_zoom','Footage zoom (%)',100,100,250),('mask_outline','Outline width (px)',2,0,20)],
    '3D Text Carousel': [('carousel_speed','Rotation (degrees/sec)',65,-360,360),('carousel_radius','Ring radius (%)',65,20,150),('carousel_copies','Text copies',5,3,12),('carousel_axis','Rotation axis','Horizontal',['Horizontal','Vertical'],None)],
    'Electric Text': [('electric_arcs','Electrical arcs',12,1,40),('electric_reach','Arc reach (%)',45,5,150),('electric_rate','Flicker rate (Hz)',18,1,60),('electric_glow','Glow (%)',70,0,100)],
    'Audio Wave Typography': [('wave_height','Wave height (%)',65,0,200),('wave_speed','Wave speed (%)',100,0,300),('wave_tilt','Letter tilt (%)',40,0,100),('wave_source','Animation source','Spectrum',['Spectrum','Selected band','Sine wave'],None)],
    'Shutter Slice': [('shutter_count','Number of slices',12,2,40),('shutter_time','Assembly time (ms)',900,50,5000),('shutter_spread','Displacement (%)',100,0,300),('shutter_axis','Slice orientation','Horizontal',['Horizontal','Vertical'],None)],
}
