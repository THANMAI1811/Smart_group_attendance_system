% Step 4: Data Augmentation
% Expands dataset by creating variations of each cropped face
% Input: dataset_cropped/   Output: dataset_augmented/

input_path  = "D:\dNi\croppedFace";
output_path = "D:\dNi\dataAugmentation";

if ~exist(output_path, 'dir')
    mkdir(output_path);
end

students = dir(input_path);
students = students([students.isdir] & ~startsWith({students.name}, '.'));

total_original   = 0;
total_augmented  = 0;

for i = 1:length(students)
    student_name = students(i).name;
    folder    = fullfile(input_path,  student_name);
    out_folder = fullfile(output_path, student_name);

    if ~exist(out_folder, 'dir')
        mkdir(out_folder);
    end

    img_files = [dir(fullfile(folder, '*.jpg')); dir(fullfile(folder, '*.png'))];
    aug_count = 0;

    for j = 1:length(img_files)
        img_path = fullfile(folder, img_files(j).name);
        img = imread(img_path);

        [~, fname, ~] = fileparts(img_files(j).name);

        % --- Save original ---
        imwrite(img, fullfile(out_folder, [fname '_orig.jpg']));
        aug_count = aug_count + 1;

        % --- 1. Horizontal flip ---
        imwrite(fliplr(img), fullfile(out_folder, [fname '_flip.jpg']));
        aug_count = aug_count + 1;

        % --- 2. Brighten ---
        brightened = imadjust(img, [], [], 1.3);
        imwrite(brightened, fullfile(out_folder, [fname '_bright.jpg']));
        aug_count = aug_count + 1;

        % --- 3. Darken ---
        darkened = imadjust(img, [], [], 0.7);
        imwrite(darkened, fullfile(out_folder, [fname '_dark.jpg']));
        aug_count = aug_count + 1;

        % --- 4. Slight Gaussian blur (simulates soft focus) ---
        blurred = imgaussfilt(img, 1.2);
        imwrite(blurred, fullfile(out_folder, [fname '_blur.jpg']));
        aug_count = aug_count + 1;

        % --- 5. Add slight noise ---
        noisy = imnoise(img, 'gaussian', 0, 0.003);
        imwrite(noisy, fullfile(out_folder, [fname '_noise.jpg']));
        aug_count = aug_count + 1;

        % --- 6. Rotate +10 degrees ---
        rotated_r = imrotate(img, 10, 'bilinear', 'crop');
        imwrite(rotated_r, fullfile(out_folder, [fname '_rot10.jpg']));
        aug_count = aug_count + 1;

        % --- 7. Rotate -10 degrees ---
        rotated_l = imrotate(img, -10, 'bilinear', 'crop');
        imwrite(rotated_l, fullfile(out_folder, [fname '_rot-10.jpg']));
        aug_count = aug_count + 1;

    end

    fprintf('%-20s → original: %d  augmented: %d\n', student_name, length(img_files), aug_count);
    total_original  = total_original  + length(img_files);
    total_augmented = total_augmented + aug_count;
end

fprintf('\nOriginal images  : %d\n', total_original);
fprintf('Augmented images : %d\n', total_augmented);
fprintf('Expansion factor : %.1fx\n', total_augmented / total_original);
fprintf('Saved to "%s"\n', output_path);