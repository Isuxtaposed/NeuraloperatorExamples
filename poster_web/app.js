document.addEventListener('DOMContentLoaded', () => {
    // Theme Toggle (Classic Light vs Modern Dark)
    const themeToggleBtn = document.getElementById('theme-toggle');
    const bodyElement = document.body;
    let currentTheme = 'classic'; // 'classic' (default) or 'dark'

    themeToggleBtn.addEventListener('click', () => {
        if (currentTheme === 'classic') {
            bodyElement.classList.remove('classic-theme');
            bodyElement.classList.add('dark-theme');
            themeToggleBtn.innerHTML = '<i class="fa-solid fa-sun"></i> <span>Light Theme</span>';
            currentTheme = 'dark';
        } else {
            bodyElement.classList.remove('dark-theme');
            bodyElement.classList.add('classic-theme');
            themeToggleBtn.innerHTML = '<i class="fa-solid fa-moon"></i> <span>Dark Theme</span>';
            currentTheme = 'classic';
        }
    });

    // View Mode Toggle (Reader Mode vs Poster Mode)
    const viewToggleBtn = document.getElementById('view-toggle');
    const posterContainer = document.getElementById('poster-container');
    let viewMode = 'poster'; // 'poster' or 'responsive'

    viewToggleBtn.addEventListener('click', () => {
        if (viewMode === 'poster') {
            posterContainer.classList.add('responsive-view');
            viewToggleBtn.innerHTML = '<i class="fa-solid fa-grip-horizontal"></i> <span>Poster Mode</span>';
            viewMode = 'responsive';
        } else {
            posterContainer.classList.remove('responsive-view');
            viewToggleBtn.innerHTML = '<i class="fa-solid fa-arrows-alt"></i> <span>Reader Mode</span>';
            viewMode = 'poster';
        }
    });
});
