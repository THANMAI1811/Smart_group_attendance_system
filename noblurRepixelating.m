%************************************************************************
% scale_augmentation_noblur.m
% Completely eliminates blur using lanczos + unsharp masking

input_path  = 'D:\dNi\croppedFace\';
output_path = 'D:\dNi\dataAugmentation\';

sim_sizes = [15, 20, 30, 40, 50];

students = dir(input_path);
students = students([students.isdir] & ~startsWith({students.name}, '.'));

total_added = 0;

for i = 1:length(students)
    student_name = students(i).name;
    in_folder    = fullfile(input_path,  student_name);
    out_folder   = fullfile(output_path, student_name);

    if ~exist(out_folder, 'dir')
        mkdir(out_folder);
    end

    img_files = [dir(fullfile(in_folder, '*.jpg'));
                 dir(fullfile(in_folder, '*.png'))];

    added = 0;

    for j = 1:length(img_files)
        img_path = fullfile(in_folder, img_files(j).name);
        img      = imread(img_path);
        [~, fname, ~] = fileparts(img_files(j).name);

        for s = 1:length(sim_sizes)
            small_size = sim_sizes(s);

            % Step 1: Downscale using lanczos (sharpest downscale)
            img_small = imresize(img, [small_size small_size], 'lanczos3');

            % Step 2: Upscale back to 128x128 using lanczos
            img_up = imresize(img_small, [128 128], 'lanczos3');

            % Step 3: Unsharp masking — removes blur completely
            % Radius=2, Amount=1.5, Threshold=0 gives maximum sharpness
            img_sharp = imsharpen(img_up, ...
                'Radius',    2.0, ...
                'Amount',    1.5, ...
                'Threshold', 0);

            % Step 4: Contrast enhancement — makes features pop
           % Apply contrast enhancement to each channel separately
img_final = zeros(size(img_sharp), 'uint8');
for c = 1:3
    img_final(:,:,c) = imadjust(img_sharp(:,:,c));
end

            % Save
            out_name = fullfile(out_folder, ...
                sprintf('%s_dist%02dpx.jpg', fname, small_size));
            imwrite(img_final, out_name);
            added = added + 1;
        end
    end

    fprintf('%-20s → added %d distance-simulated images\n', student_name, added);
    total_added = total_added + added;
end

fprintf('\nTotal images added : %d\n', total_added);
fprintf('Each student gets  : %d new images\n', length(sim_sizes) * ...
    numel(dir(fullfile(input_path, students(1).name, '*.jpg'))));
fprintf('\nNow run encode_faces.py to update encodings!\n');