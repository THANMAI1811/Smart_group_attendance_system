%********************************************************************
%%%%%My main code to change pixels to smaller sizes and train
%%%%%Crop--Augment--do this--endcode--run yolo and res_zones and recognise
% scale_augmentation.m
% Adds downscaled versions of faces to simulate back row distance

input_path  = 'D:\dNi\croppedFace\';
output_path = 'D:\dNi\dataAugmentation\';

% Scales to simulate different distances
% 10px, 15px, 20px, 30px → upscaled back to 128x128
sim_sizes = [10, 15, 20, 30, 40];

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

            % Downscale to simulate distance
            img_small = imresize(img, [small_size small_size]);

            % Upscale back to 128x128 (simulates what camera sees)
            img_back  = imresize(img_small, [128 128], 'bicubic');

            % Save
            out_name = fullfile(out_folder, ...
                sprintf('%s_scale%02dpx.jpg', fname, small_size));
            imwrite(img_back, out_name);
            added = added + 1;
        end
    end

    fprintf('%-20s → added %d scale-augmented images\n', student_name, added);
    total_added = total_added + added;
end

fprintf('\nTotal scale-augmented images added: %d\n', total_added);
fprintf('Now re-run encode_faces.py to update encodings.pkl\n');