// Keep the namespace object used by the document reader internal to the library module.
// With preserveModules, using that module directly as the public entry leaks `library_exports`.
export * from '../src/std/library/index'
