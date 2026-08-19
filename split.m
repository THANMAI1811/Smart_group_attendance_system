% Step 1: Extract frames from classroom video
% Place your video file in the same folder as this script

video_path ="D:\D & I -20260527T140807Z-3-001\D & I\VINAY VR.mp4";  % Change to your video filename
output_folder = "C:\Users\thanm\OneDrive\Desktop\dNi\splitImages\Vinay_Vardhan";

% Create output folder if it doesn't exist
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

v = VideoReader(video_path);

total_frames = floor(v.Duration * v.FrameRate);
fprintf('Video duration : %.1f seconds\n', v.Duration);
fprintf('Frame rate     : %.1f fps\n', v.FrameRate);
fprintf('Total frames   : %d\n', total_frames);

% Extract every 10th frame (gives ~3 frames/sec — enough variety, not too many)
frame_interval = 5;
saved_count = 0;
frame_num = 0;

while hasFrame(v)
    frame = readFrame(v);
    frame_num = frame_num + 1;

    if mod(frame_num, frame_interval) == 0
        filename = fullfile(output_folder, sprintf('frame_%04d.jpg', frame_num));
        imwrite(frame, filename);
        saved_count = saved_count + 1;
    end
end

fprintf('\nDone! Saved %d frames to "%s" folder.\n', saved_count, output_folder);