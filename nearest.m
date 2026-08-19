%********************************************************
% scale_augmentation_crisp.m


% No blur — direct nearest neighbor only, no sharpening needed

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

            % Step 1: Downscale to simulate distance
            img_small = imresize(img, [small_size small_size], 'nearest');

            % Step 2: Upscale back to 128x128 using nearest
            % nearest neighbor = no blur, pixelated but crisp edges
            img_up = imresize(img_small, [128 128], 'nearest');

            % Save — no further processing needed
            out_name = fullfile(out_folder, ...
                sprintf('%s_dist%02d.jpg', fname, small_size));
            imwrite(img_up, out_name);
            added = added + 1;
        end
    end

    fprintf('%-20s → added %d images\n', student_name, added);
    total_added = total_added + added;
end

fprintf('\nTotal added: %d\n', total_added);
fprintf('Now re-run encode_faces.py\n');